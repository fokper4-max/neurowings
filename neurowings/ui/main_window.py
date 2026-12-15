#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NeuroWings - Главное окно приложения (v2.2.0)
"""

import html
import inspect
import logging
import sqlite3
import math
import copy
import csv
import os
import json
import re
import sys
import tempfile
import threading
from pathlib import Path, PureWindowsPath
from typing import Dict, Optional, List, Tuple
from urllib.request import Request as UrlRequest, urlopen as url_urlopen
from urllib.error import HTTPError as UrlHTTPError, URLError as UrlURLError

from ..core import (
    APP_NAME, APP_VERSION, APP_AUTHOR, APP_MAX_URL, APP_TELEGRAM_LABEL, APP_TELEGRAM_URL,
    APP_GITHUB_REPO, APP_GITHUB_RELEASES_API_URL, APP_GITHUB_RELEASES_HTML_URL, APP_UPDATE_FEED_URL,
    NUM_POINTS,
    COLOR_NORMAL, COLOR_YOLO, COLOR_STAGE1, COLOR_STAGE2, COLOR_GT,
    DEFAULT_POINT_RADIUS, YOLO_TO_WINGSDIG,
    ALLOWED_IMAGE_EXTENSIONS, format_breed_ru,
    WingPoint, BBox, Wing, ImageData, EditMode,
    get_device, load_stage2_model, load_stage2_portable_model, load_subpixel_model,
    TORCH_AVAILABLE, TORCH_IMPORT_ERROR, TORCHVISION_MODELS_AVAILABLE,
    TORCHVISION_MODELS_IMPORT_ERROR
)
from ..core.point_checks import review_points
from ..core.update_manager import (
    classify_version_relation,
    compare_versions,
    create_windows_update_script,
    is_direct_download_url,
    launch_windows_update_script,
    load_update_prefs,
    resolve_updated_exe_path,
    copy_versioned_exe,
    save_update_prefs,
)
from ..core.image_io import (
    read_image_dpi,
    read_pixmap,
    read_pixmap_for_display,
    read_display_tiles,
    evict_image_cache,
    clear_image_cache,
    image_size,
    validate_image,
    preload_rgb_parallel,
)
from ..core.image_split import (
    SplitRegion,
    ROTATION_OPTIONS,
    detect_family_regions,
    generate_grid_regions,
)
from ..core.project_io import (
    FAMILY_FIELDS,
    _MERGED_CACHE_LOCK,
    _read_calc_prefs,
    _write_atomic,
    files_fingerprint,
    find_image_for_tps,
    load_imported_measurements,
    load_merged_meta_cache,
    load_project,
    make_merged_paths_key,
    neighboring_tps_path,
    project_owns_tps,
    project_path_for_write,
    remember_scan_version,
    save_imported_measurements,
    save_merged_meta_cache,
    save_project,
    scan_unchanged,
    tps_fingerprint,
    tps_reserved_by_sibling,
)
from ..core.tps_io import inspect_tps_format, load_tps_into_image, save_tps_from_image
from ..core.image_orientation import (
    TRANSFORMS, backup_once, install_orientation, stage_orientation, unused_copy_path,
)
from ..core.aek_io import (
    parse_aek_file,
    load_aek_into_image,
    save_aek_from_image,
    save_aek_from_wings,
)
from ..core.pdf_passport import export_apiary_pdf_folder, generate_apiary_pdf_book
from ..core.breed_standards import load_custom_breed_standards
from ..core.calculations import (
    P4_STYLE_BALANCED,
    P4_STYLE_LABELS,
    normalize_p4_style,
)
from ..core.colony_analysis import (
    BREED_SCORE_MODE_EXCEL,
    BREED_SCORE_MODE_THRESHOLD_90,
    normalize_breed_score_mode,
)
from ..core import landmarks19
from ..core.licensing import LicenseManager, Tps19LicenseError, require_tps19_write_access
from ..core.breeding_passport import generate_breeding_passport_360_pdf
from ..core.hardware_profiler import HardwareProfiler, POWER_MODES
try:
    from ..core import ai_interpreter as _ai_interpreter_mod
    DEFAULT_AI_BASE_URL = _ai_interpreter_mod.DEFAULT_AI_BASE_URL
    DEFAULT_AI_PRIMARY_MODEL = _ai_interpreter_mod.DEFAULT_AI_PRIMARY_MODEL
    DEFAULT_AI_FALLBACK_MODEL = _ai_interpreter_mod.DEFAULT_AI_FALLBACK_MODEL
    resolve_effective_ai_config = _ai_interpreter_mod.resolve_effective_ai_config
    request_ai_interpretation = _ai_interpreter_mod.request_ai_interpretation
except Exception:
    _ai_interpreter_mod = None
    DEFAULT_AI_BASE_URL = "https://freshapplestudio.ru/uf-api/v1"
    DEFAULT_AI_PRIMARY_MODEL = "neurowings-morpho"
    DEFAULT_AI_FALLBACK_MODEL = "neurowings-morpho-fallback"
    resolve_effective_ai_config = None
    request_ai_interpretation = None

_ORIG_RESOLVE_AI_CONFIG = resolve_effective_ai_config
_ORIG_REQUEST_AI_INTERP = request_ai_interpretation
_DETACHED_AI_THREADS: List[object] = []


def _coordinates_only(path: Path) -> bool:
    return path.suffix.lower() in (".aek", ".csv", ".dw", ".txt", ".tps")


from ..core.wing_order import sort_wings_by_rows


def _sort_recognized_wings(wings):
    return sort_wings_by_rows(wings)


def _restrict_scan_modes(image: ImageData, drone_allowed: bool, science_allowed: bool) -> None:
    if not drone_allowed and getattr(image, "caste", "worker") == "drone":
        image.caste = "worker"
    if not science_allowed and getattr(image, "science_mode", False):
        image.science_mode = False


def _sanitize_secret(text: str, secret: str) -> str:
    """Убрать API-ключ из любых сообщений и логов, чтобы ключ никогда не раскрывался."""
    out = str(text or "")
    sec = str(secret or "").strip()
    if sec and sec in out:
        out = out.replace(sec, "***")
    return out


def _get_resolve_ai_config_fn():
    if resolve_effective_ai_config is not _ORIG_RESOLVE_AI_CONFIG and resolve_effective_ai_config is not None:
        return resolve_effective_ai_config
    try:
        from ..core import ai_interpreter as _mod
        fn = getattr(_mod, "resolve_effective_ai_config", None)
        if fn is not None:
            return fn
    except Exception:
        pass
    return resolve_effective_ai_config


def _get_request_ai_interpretation_fn():
    if request_ai_interpretation is not _ORIG_REQUEST_AI_INTERP and request_ai_interpretation is not None:
        return request_ai_interpretation
    try:
        from ..core import ai_interpreter as _mod
        fn = getattr(_mod, "request_ai_interpretation", None)
        if fn is not None:
            return fn
    except Exception:
        pass
    return request_ai_interpretation

from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGraphicsScene, QGraphicsPixmapItem, QGraphicsTextItem, QListWidget, QListWidgetItem,
    QPushButton, QToolButton, QLabel, QCheckBox, QGroupBox, QComboBox,
    QSplitter, QToolBar, QFileDialog, QMessageBox, QProgressBar,
    QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView,
    QScrollArea, QShortcut, QRadioButton, QButtonGroup, QAction, QTabWidget, QGridLayout,
    QApplication, QMenu, QSizePolicy, QDialog, QDialogButtonBox, QProgressDialog, QTextBrowser,
    QSpinBox, QInputDialog, QLineEdit, QTextEdit
)
from PyQt5.QtCore import Qt, pyqtSignal, QTimer, QUrl, QThread
from PyQt5.QtGui import QPixmap, QColor, QKeySequence, QPen, QFont, QDesktopServices, QTransform

from .graphics_items import (
    PointItem, WingLabelItem, BBoxItem, MeasurementLineItem, SplitRegionItem
)
from .graphics_view import ZoomableGraphicsView
from .analysis_widget import AnalysisWidget
from .graphs_widget import GraphsWidget
from .interpretation_widget import InterpretationWidget, GlobalInterpretationWidget
from .batch_widget import BatchResultsWidget
from .dialogs import LicenseDialog, PointSettingsDialog, install_russian_dialog_buttons
from .apiary_db_widget import ApiaryDbWidget
from .scutum_dialog import ScutumCaliperDialog
from .wing_guide_widget import WingGuideWidget, BeekeeperGuideDialog

from ..workers import ProcessingWorker, UpdateCheckWorker, UpdateDownloadWorker
from ..workers.split import SplitWorker


class _AIConnectionTestWorker(QThread):
    """Асинхронная проверка связи с ИИ (флагман + резервная модель) без заморозки окна."""

    finished_result = pyqtSignal(bool, str)

    def __init__(
        self,
        api_key: str,
        base_url: str,
        primary_model: str,
        fallback_model: str = "",
        parent=None,
    ):
        super().__init__(parent)
        self._api_key = str(api_key or "").strip()
        self._base_url = str(base_url or DEFAULT_AI_BASE_URL).strip()
        self._primary_model = str(primary_model or DEFAULT_AI_PRIMARY_MODEL).strip()
        self._fallback_model = str(fallback_model or "").strip()
        self._stop_event = threading.Event()

    def stop(self):
        self._stop_event.set()
        try:
            self.requestInterruption()
        except Exception:
            pass

    def is_stopped(self) -> bool:
        return self._stop_event.is_set() or self.isInterruptionRequested()

    def _call_request_fn(self, req_fn):
        test_payload = {
            "sample_name": "Проверка связи НейроКрылья",
            "wings_analyzed": 30,
            "dominant_breed_ru": "Карника",
            "target_breed_ru": "Карника",
            "mating_mode": "purebred",
            "total_score": 16,
            "max_score": 18,
            "verdict_title": "Чистопородная семья",
            "ci_mean": 2.65,
            "dsa_mean": 3.5,
            "hi_mean": 1.05,
            "id_wings_pct": 93.3,
        }
        models_list = [m for m in (self._primary_model, self._fallback_model) if m]
        candidate_values = {
            "payload": test_payload,
            "data": test_payload,
            "kind": "colony",
            "prompt": "Коротко подтверди, что связь с ИИ работает (1 предложение).",
            "user_prompt": "Коротко подтверди, что связь с ИИ работает (1 предложение).",
            "api_key": self._api_key,
            "base_url": self._base_url,
            "primary_model": self._primary_model,
            "model": self._primary_model,
            "fallback_model": self._fallback_model,
            "models": models_list,
            "client": None,
            "custom_client": None,
            "force_refresh": True,
            "timeout": 15.0,
            "timeout_primary": 15.0,
            "timeout_fallback": 15.0,
            "timeout_sec": 15.0,
            "timeout_s": 15.0,
            "max_tokens": 64,
            "temperature": 0.0,
            "stop_event": self._stop_event,
            "cancel_event": self._stop_event,
            "cancel_check": self.is_stopped,
            "is_cancelled": self.is_stopped,
        }
        try:
            sig = inspect.signature(req_fn)
            params = sig.parameters
        except (TypeError, ValueError):
            params = {}

        if not params or (
            any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            and not any(name in params for name in ("payload", "api_key", "primary_model", "model"))
        ):
            return req_fn(
                test_payload,
                kind="colony",
                api_key=self._api_key,
                base_url=self._base_url,
                primary_model=self._primary_model,
                fallback_model=self._fallback_model,
                custom_client=None,
                force_refresh=True,
                timeout_primary=15.0,
                timeout_fallback=15.0,
            )

        pos_args = []
        kw_args = {}
        for name, param in params.items():
            if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                continue
            if name in candidate_values:
                if param.kind == inspect.Parameter.POSITIONAL_ONLY:
                    pos_args.append(candidate_values[name])
                else:
                    kw_args[name] = candidate_values[name]
            elif param.default is inspect.Parameter.empty:
                if name in ("scope", "kind"):
                    val = "colony"
                elif name in ("is_global", "global_mode"):
                    val = False
                else:
                    val = ""
                if param.kind == inspect.Parameter.POSITIONAL_ONLY:
                    pos_args.append(val)
                else:
                    kw_args[name] = val
        return req_fn(*pos_args, **kw_args)

    def _probe_direct_http(self):
        endpoint = self._base_url.rstrip("/") + "/chat/completions"
        models_to_try = [self._primary_model]
        if self._fallback_model and self._fallback_model != self._primary_model:
            models_to_try.append(self._fallback_model)
        last_error = "сервер не ответил"
        for idx, model_name in enumerate(models_to_try):
            if self.is_stopped():
                return {"ok": False, "error": "Проверка отменена"}
            body = json.dumps(
                {
                    "model": model_name,
                    "messages": [{"role": "user", "content": "Ответь одним словом: ОК"}],
                    "max_tokens": 16,
                    "temperature": 0.0,
                },
                ensure_ascii=False,
            ).encode("utf-8")
            req = UrlRequest(
                endpoint,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self._api_key}",
                },
                method="POST",
            )
            try:
                with url_urlopen(req, timeout=15.0) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                parsed = json.loads(raw)
                actual_model = str(parsed.get("model") or model_name)
                return {
                    "ok": True,
                    "model_used": actual_model,
                    "used_fallback": idx > 0,
                }
            except UrlHTTPError as e:
                last_error = f"HTTP {e.code} ({model_name})"
            except UrlURLError as e:
                last_error = f"нет связи с сервером ({getattr(e, 'reason', e)})"
            except Exception as e:
                last_error = str(e)
        return {"ok": False, "error": last_error}

    def _parse_response(self, res) -> Tuple[bool, str, bool, str]:
        if isinstance(res, dict):
            model_used = str(res.get("model_used") or res.get("model") or self._primary_model)
            err = str(
                res.get("error_ru")
                or res.get("error")
                or res.get("error_message")
                or res.get("detail")
                or ""
            ).strip()
            text = str(res.get("text") or res.get("content") or "").strip()
            if "ok" in res:
                ok = bool(res.get("ok"))
            elif "status" in res:
                ok = str(res.get("status")).lower() in ("ok", "success")
            else:
                ok = (not err) and bool(text)
            used_fb = bool(
                res.get("used_fallback")
                or res.get("fallback_used")
                or (
                    self._fallback_model
                    and model_used == self._fallback_model
                    and self._primary_model != self._fallback_model
                )
            )
            return ok, model_used, used_fb, err

        if isinstance(res, tuple):
            if len(res) >= 3 and isinstance(res[0], bool):
                ok_v, msg_v, mdl_v = res[0], str(res[1] or ""), str(res[2] or self._primary_model)
                used_fb = bool(self._fallback_model and mdl_v == self._fallback_model and self._primary_model != self._fallback_model)
                return ok_v, mdl_v, used_fb, ("" if ok_v else msg_v)
            if len(res) >= 2:
                txt_v, mdl_v = str(res[0] or ""), str(res[1] or self._primary_model)
                ok_v = bool(txt_v) and not txt_v.lower().startswith("ошибка")
                used_fb = bool(self._fallback_model and mdl_v == self._fallback_model and self._primary_model != self._fallback_model)
                return ok_v, mdl_v, used_fb, ("" if ok_v else txt_v)

        if isinstance(res, str):
            txt = res.strip()
            ok_v = bool(txt) and not txt.lower().startswith("ошибка")
            return ok_v, self._primary_model, False, ("" if ok_v else txt)

        if res is not None:
            model_used = str(
                getattr(res, "model_used", None)
                or getattr(res, "model", None)
                or self._primary_model
            )
            err = str(
                getattr(res, "error", None)
                or getattr(res, "error_message", None)
                or ""
            ).strip()
            text = str(
                getattr(res, "text", None)
                or getattr(res, "content", None)
                or ""
            ).strip()
            ok_attr = getattr(res, "ok", None)
            if ok_attr is not None:
                ok = bool(ok_attr)
            else:
                status_attr = getattr(res, "status", None)
                if status_attr is not None:
                    ok = str(status_attr).lower() in ("ok", "success")
                else:
                    ok = (not err) and bool(text)
            used_fb = bool(
                getattr(res, "used_fallback", False)
                or getattr(res, "fallback_used", False)
                or (
                    self._fallback_model
                    and model_used == self._fallback_model
                    and self._primary_model != self._fallback_model
                )
            )
            return ok, model_used, used_fb, err

        return False, self._primary_model, False, "пустой ответ от сервера"

    def run(self):
        if self.is_stopped():
            return
        try:
            req_fn = _get_request_ai_interpretation_fn()
            if req_fn is not None:
                res = self._call_request_fn(req_fn)
            else:
                res = self._probe_direct_http()
            if self.is_stopped():
                return
            ok, model_used, used_fb, err = self._parse_response(res)
            model_clean = _sanitize_secret(model_used or self._primary_model, self._api_key)
            err_clean = _sanitize_secret(err, self._api_key)
            if ok:
                fb_note = " (сработала резервная модель)" if used_fb else ""
                self.finished_result.emit(
                    True,
                    f"✅ Связь работает! Ответила модель: {model_clean}{fb_note}",
                )
            else:
                self.finished_result.emit(
                    False,
                    f"📡 Нет интернета / ошибка: {err_clean or 'сервер ИИ не ответил'}",
                )
        except Exception as exc:
            if self.is_stopped():
                return
            err_clean = _sanitize_secret(str(exc), self._api_key)
            self.finished_result.emit(
                False,
                f"📡 Нет интернета / ошибка: {err_clean or 'не удалось подключиться'}",
            )


class MainWindow(QMainWindow):
    """Главное окно приложения NeuroWings"""

    def __init__(self):
        super().__init__()
        install_russian_dialog_buttons()
        self._gpt_config_path = Path.home() / ".neuroWingHybrid_gpt.json"
        self.gpt_client = None
        self.gpt_api_key = ""
        self._gpt_custom_key = ""
        self.gpt_base_url = DEFAULT_AI_BASE_URL
        self.gpt_model = DEFAULT_AI_PRIMARY_MODEL
        self.gpt_fallback_model = DEFAULT_AI_FALLBACK_MODEL
        self.gpt_enabled = False
        self.gpt_auto_enabled = False
        self.gpt_key_source = "none"
        self.gpt_has_embedded_key = False
        self._ai_test_workers: List[QThread] = []
        self._load_gpt_config()
        self.setWindowTitle(f"{APP_NAME} v{APP_VERSION}")
        self.resize(1500, 950)
        self.setAcceptDrops(True)

        # Данные
        self.images: Dict[str, ImageData] = {}
        self._undo_stack = []
        self._redo_stack = []
        self.current_image: Optional[ImageData] = None
        self.target_breed: str = "auto"
        self.mating_mode: str = "purebred"
        self._merged_queen_number: str = ""
        self._merged_tergite_color: str = ""
        self._merged_comb_age: str = ""
        self._merged_paths_key: Optional[str] = None
        load_custom_breed_standards()
        self._merged_apiary = ""
        self._merged_notes = ""
        self._calc_prefs_path = Path.home() / ".neurowings_calc_prefs.json"
        prefs = self._load_calc_prefs_dict()
        license_manager = LicenseManager()
        self.caste: str = "worker"
        if prefs.get("caste") == "drone" and license_manager.check_feature("drone_mode")[0]:
            self.caste = "drone"
        self.science_mode: bool = (
            bool(prefs.get("science_mode")) and license_manager.check_feature("mahalanobis_cva")[0]
        )
        if prefs.get("mating_mode") == "free_mated":
            self.mating_mode = "free_mated"
        self.current_folder: Optional[Path] = self._load_last_folder()
        self.breed_score_mode: str = self._load_breed_score_mode()
        self.p4_style: str = self._load_p4_style()
        self.local_refinement = prefs.get("local_refinement") is not False

        # Модели и вычислительный профиль железа
        mode = prefs.get("power_mode")
        self.compute_profile = HardwareProfiler.apply_profile(
            mode if isinstance(mode, str) and mode in POWER_MODES else "auto"
        )
        self.device = get_device()
        self.model_det = None
        self.model_pose = None
        self.model_stage2 = None
        self.model_stage2_portable = None
        self.model_subpixel = None
        self.single_wing_mode = False
        self.left_collapsed = False
        self.right_collapsed = False
        self._saved_splitter_sizes = None
        self._saved_left_size = 180
        self._saved_right_size = 280
        self._ui_font_px = 13

        # Состояние UI
        self.pixmap_items: List[QGraphicsPixmapItem] = []
        self.pixmap_item: Optional[QGraphicsPixmapItem] = None
        self.point_items: List[PointItem] = []
        self.wing_labels = []
        self.bbox_items = []
        self.measurement_lines = []
        self.split_regions: List[SplitRegion] = []
        self.split_region_items: List[SplitRegionItem] = []
        self.split_worker = None
        self.worker = None
        self._recognition_pending = False
        self._applying_recognition_results = False
        self._deferred_recognition_error = None
        self._close_retry_scheduled = False
        self._current_display_is_proxy = False
        self._split_source: Optional[Tuple[str, int, bool]] = None
        self._split_auto_process: bool = False
        self.edit_mode = EditMode.VIEW
        self.selected_wing_idx = -1
        self.adding_points: List[Tuple[float, float]] = []
        self.temp_add_items = []
        self._updating_wings_table = False
        self._last_checked_paths: Tuple[str, ...] = ()
        self._merged_colony_custom_name: str = ""
        self._merged_colony_sources_key: Tuple[str, ...] = ()

        # Настройки точек
        self.point_color = COLOR_NORMAL
        self._custom_point_color_set = False
        self.point_radius = DEFAULT_POINT_RADIUS

        # Флаги отображения (все выключены по умолчанию)
        self.show_gt = False
        self.show_yolo = False
        self.show_stage1 = False
        self.show_stage2 = False
        self.show_bboxes = False
        self.show_measurement_lines = False
        self.expert_mode = False
        self._update_info = None
        self._available_releases: List[dict] = []
        self._selected_release_info: Optional[dict] = None
        self._latest_remote_version: str = ""
        self._updating_version_selector: bool = False
        self._update_check_worker = None
        self._update_download_worker = None
        self._update_progress_dialog = None
        self._update_shutdown_pending = False
        self._skip_unsaved_prompt = False
        self._closing = False

        self._setup_ui()
        self._setup_menu()
        self._setup_toolbar()
        self._setup_shortcuts()
        self._apply_screen_adaptation()
        self._apply_light_theme()
        self._show_empty_canvas_hint()
        self._load_models()
        startup_folder = os.environ.get("NEUROWINGS_OPEN_FOLDER", "").strip()
        if startup_folder and Path(startup_folder).is_dir():
            self.current_folder = Path(startup_folder)
            QTimer.singleShot(100, self._load_folder)
        if os.environ.get("QT_QPA_PLATFORM") != "offscreen":
            QTimer.singleShot(1500, self._auto_check_for_updates)

    def _setup_ui(self):
        """Настройка пользовательского интерфейса"""
        central = QWidget()
        self.setCentralWidget(central)

        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        self.update_banner = QWidget()
        self.update_banner.setVisible(False)
        self.update_banner.setStyleSheet(
            "background-color: #fff3cd; border-bottom: 1px solid #e0c36c;"
        )
        banner_layout = QHBoxLayout(self.update_banner)
        banner_layout.setContentsMargins(12, 6, 12, 6)

        self.lbl_update_banner = QLabel("")
        self.lbl_update_banner.setWordWrap(True)
        banner_layout.addWidget(self.lbl_update_banner, 1)

        self.btn_update_banner = QPushButton("Обновить")
        self.btn_update_banner.clicked.connect(self._start_pending_update)
        banner_layout.addWidget(self.btn_update_banner)

        self.btn_hide_update_banner = QPushButton("Позже")
        self.btn_hide_update_banner.clicked.connect(self._hide_update_banner)
        banner_layout.addWidget(self.btn_hide_update_banner)

        root_layout.addWidget(self.update_banner)

        self.main_splitter = QSplitter(Qt.Horizontal)
        root_layout.addWidget(self.main_splitter, 1)

        # ЛЕВАЯ ПАНЕЛЬ - список файлов
        self.left_panel = QWidget()
        left_layout = QVBoxLayout(self.left_panel)
        left_layout.setContentsMargins(5, 5, 5, 5)

        files_header = QHBoxLayout()
        files_header.setSpacing(3)
        files_label = QLabel("📁 Файлы")
        files_label.setStyleSheet("font-weight: bold;")
        files_header.addWidget(files_label)
        files_header.addStretch()

        compact_btn_style = "QToolButton { padding: 2px 0px; }"

        self.btn_select_all = QToolButton()
        self.btn_select_all.setText("✓")
        self.btn_select_all.setFixedWidth(26)
        self.btn_select_all.setStyleSheet(compact_btn_style)
        self.btn_select_all.setToolTip("Выбрать все файлы для пакетной обработки")
        self.btn_select_all.clicked.connect(self._select_all_files)
        files_header.addWidget(self.btn_select_all)

        self.btn_select_none = QToolButton()
        self.btn_select_none.setText("✗")
        self.btn_select_none.setFixedWidth(26)
        self.btn_select_none.setStyleSheet(compact_btn_style)
        self.btn_select_none.setToolTip("Снять выбор со всех файлов")
        self.btn_select_none.clicked.connect(self._deselect_all_files)
        files_header.addWidget(self.btn_select_none)

        self.btn_remove_file = QToolButton()
        self.btn_remove_file.setText("🗑")
        self.btn_remove_file.setFixedWidth(30)
        self.btn_remove_file.setStyleSheet(compact_btn_style)
        self.btn_remove_file.setToolTip(
            "Убрать текущий файл (или отмеченные галочкой файлы) из списка работы - исходный файл на диске сохранится"
        )
        self.btn_remove_file.clicked.connect(self._remove_files_action)
        files_header.addWidget(self.btn_remove_file)

        left_layout.addLayout(files_header)

        self.file_list = QListWidget()
        self.file_list.itemClicked.connect(self._on_file_clicked)
        self.file_list.currentRowChanged.connect(self._on_file_row_changed)
        self.file_list.itemChanged.connect(self._on_file_item_changed)
        self.file_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.file_list.customContextMenuRequested.connect(self._show_file_list_context_menu)
        left_layout.addWidget(self.file_list)

        self.lbl_files_stats = QLabel("0 файлов")
        left_layout.addWidget(self.lbl_files_stats)

        self.left_panel.setMaximumWidth(210)
        self.main_splitter.addWidget(self.left_panel)

        # ЦЕНТРАЛЬНАЯ ПАНЕЛЬ
        center_widget = QWidget()
        center_widget.setMinimumWidth(420)
        center_widget.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        center_layout = QVBoxLayout(center_widget)
        center_layout.setContentsMargins(0, 0, 0, 0)

        self.tab_widget = QTabWidget()
        self.tab_widget.setMinimumWidth(420)
        self.tab_widget.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.tab_widget.setUsesScrollButtons(True)
        self.tab_widget.tabBar().setExpanding(False)
        self.tab_widget.tabBar().setElideMode(Qt.ElideNone)

        # Вкладка изображения
        image_tab = QWidget()
        image_layout = QVBoxLayout(image_tab)
        image_layout.setContentsMargins(0, 0, 0, 0)

        # Панель инструмента «Ножницы» (разбивка общего скана на отдельные файлы семей)
        self.split_bar = QWidget()
        self.split_bar.setObjectName("splitBar")
        self.split_bar.setStyleSheet(
            "#splitBar { background-color: #eef7ff; border-bottom: 1px solid #90cdf4; }"
            "#splitBar QPushButton { padding: 4px 8px; }"
            "#splitBar QToolButton { padding: 3px 6px; }"
        )
        split_bar_layout = QVBoxLayout(self.split_bar)
        split_bar_layout.setContentsMargins(8, 5, 8, 5)
        split_bar_layout.setSpacing(4)

        split_row1 = QHBoxLayout()
        split_row1.setSpacing(5)

        self.btn_split_auto = QPushButton("✨ Авто-поиск семей")
        self.btn_split_auto.setToolTip("Автоматически найти все семьи на скане по белым зазорам")
        self.btn_split_auto.clicked.connect(self._auto_detect_split_regions)
        split_row1.addWidget(self.btn_split_auto)

        lbl_grid = QLabel("Сетка:")
        lbl_grid.setStyleSheet("background: transparent;")
        split_row1.addWidget(lbl_grid)

        self.spin_split_count = QSpinBox()
        self.spin_split_count.setRange(2, 20)
        self.spin_split_count.setValue(5)
        self.spin_split_count.setFixedWidth(48)
        split_row1.addWidget(self.spin_split_count)

        self.btn_split_grid_h = QPushButton("≡ Полосы")
        self.btn_split_grid_h.setToolTip("Разделить скан на равные горизонтальные полосы")
        self.btn_split_grid_h.clicked.connect(lambda: self._apply_split_grid("horizontal"))
        split_row1.addWidget(self.btn_split_grid_h)

        self.btn_split_grid_v = QPushButton("||| Колонки")
        self.btn_split_grid_v.setToolTip("Разделить скан на равные вертикальные колонки")
        self.btn_split_grid_v.clicked.connect(lambda: self._apply_split_grid("vertical"))
        split_row1.addWidget(self.btn_split_grid_v)

        split_row1.addStretch()

        self.btn_split_apply = QPushButton("✂ Разрезать (0)")
        self.btn_split_apply.setEnabled(False)
        self.btn_split_apply.setStyleSheet(
            "QPushButton { background-color: #2b8a3e; color: white; font-weight: bold; "
            "border: 1px solid #237032; border-radius: 3px; padding: 4px 9px; }"
            "QPushButton:hover { background-color: #2f9e44; }"
            "QPushButton:disabled { background-color: #adb5bd; border-color: #adb5bd; color: #f8f9fa; }"
        )
        self.btn_split_apply.clicked.connect(self._apply_split_regions)
        split_row1.addWidget(self.btn_split_apply)

        self.btn_split_clear = QPushButton("🗑 Очистить")
        self.btn_split_clear.clicked.connect(lambda: self._clear_split_regions(update_ui=True))
        split_row1.addWidget(self.btn_split_clear)

        self.btn_split_close = QToolButton()
        self.btn_split_close.setText("✖")
        self.btn_split_close.setToolTip("Закрыть Ножницы (Esc)")
        self.btn_split_close.clicked.connect(lambda: self._set_edit_mode(EditMode.VIEW))
        split_row1.addWidget(self.btn_split_close)

        split_bar_layout.addLayout(split_row1)

        split_row2 = QHBoxLayout()
        split_row2.setSpacing(6)

        lbl_rot = QLabel("Поворот вырезанных фото:")
        lbl_rot.setStyleSheet("background: transparent;")
        split_row2.addWidget(lbl_rot)

        self.combo_split_rotation = QComboBox()
        for rot_code, rot_label in ROTATION_OPTIONS:
            self.combo_split_rotation.addItem(rot_label, rot_code)
        split_row2.addWidget(self.combo_split_rotation)

        self.chk_split_auto_process = QCheckBox("⚡ Сразу распознать")
        self.chk_split_auto_process.setChecked(False)
        self.chk_split_auto_process.setStyleSheet("background: transparent;")
        split_row2.addWidget(self.chk_split_auto_process)

        split_row2.addStretch()
        split_bar_layout.addLayout(split_row2)

        self.lbl_split_hint = QLabel(
            "Обведите каждую семью прямоугольником на скане или нажмите «✨ Авто-поиск семей». "
            "Двойной клик по рамке - переименовать семью; лишнюю рамку можно удалить через ПКМ или клавишей Delete."
        )
        self.lbl_split_hint.setStyleSheet("font-size: 11px; color: #1864ab; background: transparent;")
        self.lbl_split_hint.setWordWrap(True)
        split_bar_layout.addWidget(self.lbl_split_hint)

        self.split_bar.setVisible(False)
        image_layout.addWidget(self.split_bar)

        # Компактный баннер защиты внешнего .tps (TPSDig2 / ручная разметка) с кнопкой «Распознать с нуля»
        self.tps_source_banner = QWidget()
        self.tps_source_banner.setObjectName("tpsSourceBanner")
        self.tps_source_banner.setStyleSheet(
            "#tpsSourceBanner { background-color: #fff9db; border-bottom: 1px solid #ffd43b; }"
            "#tpsSourceBanner QPushButton { padding: 3px 9px; font-weight: 600; }"
        )
        tps_ban_lay = QHBoxLayout(self.tps_source_banner)
        tps_ban_lay.setContentsMargins(10, 4, 10, 4)
        tps_ban_lay.setSpacing(8)
        self.lbl_tps_source_banner = QLabel("")
        self.lbl_tps_source_banner.setStyleSheet("color: #664d03; background: transparent;")
        self.lbl_tps_source_banner.setWordWrap(True)
        tps_ban_lay.addWidget(self.lbl_tps_source_banner, 1)
        self.btn_reprocess_fresh = QPushButton("🔄 Распознать с нуля (нейросеть)")
        self.btn_reprocess_fresh.setToolTip(
            "Распознать скан заново. До получения результата останутся прежние точки. "
            "Фото и исходный файл .tps на диске не изменятся."
        )
        self.btn_reprocess_fresh.clicked.connect(self._reprocess_from_scratch)
        tps_ban_lay.addWidget(self.btn_reprocess_fresh)
        self.btn_reload_tps = QPushButton("📂 Вернуть точки из .tps")
        self.btn_reload_tps.setToolTip("Снова загрузить сохранённые точки из файла .tps рядом со сканом")
        self.btn_reload_tps.clicked.connect(self._reload_from_tps)
        self.btn_reload_tps.setVisible(False)
        tps_ban_lay.addWidget(self.btn_reload_tps)
        self.tps_source_banner.setVisible(False)
        image_layout.addWidget(self.tps_source_banner)

        self.scene = QGraphicsScene()
        self.view = ZoomableGraphicsView(self.scene, self)
        self.view.point_clicked.connect(self._on_point_clicked)
        self.view.scene_clicked.connect(self._on_scene_clicked)
        self.view.point_moved.connect(self._on_point_moved)
        self.view.bbox_created.connect(self._on_bbox_created)
        self.view.bbox_changed.connect(self._on_bbox_changed)
        self.view.point_delete_requested.connect(self._on_point_delete)
        self.view.bbox_delete_requested.connect(self._on_bbox_delete)
        self.view.wing_reset_requested.connect(self._on_wing_reset_requested)
        self.view.bbox_recognize_requested.connect(self._on_bbox_recognize_requested)
        self.view.split_region_created.connect(self._on_split_region_created)
        self.view.split_region_changed.connect(self._on_split_region_changed)
        self.view.split_region_delete_requested.connect(self._on_split_region_delete)
        self.view.split_region_rename_requested.connect(self._on_split_region_rename)
        self.view.setFocusPolicy(Qt.StrongFocus)
        image_layout.addWidget(self.view)

        # Информационная панель
        info_bar = QWidget()
        info_layout = QHBoxLayout(info_bar)
        info_layout.setContentsMargins(10, 3, 10, 3)

        self.lbl_filename = QLabel("Файл: -")
        self.lbl_size = QLabel("Размер: -")
        self.lbl_wings_count = QLabel("Крыльев: 0")
        self.lbl_mode = QLabel("Режим: Просмотр (точки можно двигать мышкой)")

        info_layout.addWidget(self.lbl_filename)
        info_layout.addWidget(QLabel("|"))
        info_layout.addWidget(self.lbl_size)
        info_layout.addWidget(QLabel("|"))
        info_layout.addWidget(self.lbl_wings_count)
        info_layout.addStretch()
        info_layout.addWidget(self.lbl_mode)

        image_layout.addWidget(info_bar)
        self.tab_widget.addTab(image_tab, "🖼 Изображение")

        # Вкладка анализа
        self.analysis_widget = AnalysisWidget(self)
        self.analysis_widget.goto_wing_signal.connect(self._goto_wing)
        if hasattr(self.analysis_widget, "goto_source_wing_signal"):
            self.analysis_widget.goto_source_wing_signal.connect(self._goto_source_wing)
        if hasattr(self.analysis_widget, "merged_name_changed"):
            self.analysis_widget.merged_name_changed.connect(self._on_merged_name_changed)
        if hasattr(self.analysis_widget, "breed_score_mode_changed"):
            self.analysis_widget.breed_score_mode_changed.connect(self._on_breed_score_mode_changed)
        if hasattr(self.analysis_widget, "open_breed_standards_requested"):
            self.analysis_widget.open_breed_standards_requested.connect(self._show_breed_standards)
        if hasattr(self.analysis_widget, "queen_number_changed"):
            self.analysis_widget.queen_number_changed.connect(self._on_queen_number_changed)
        if hasattr(self.analysis_widget, "tergite_color_changed"):
            self.analysis_widget.tergite_color_changed.connect(self._on_tergite_color_changed)
        self.analysis_widget.comb_age_changed.connect(self._on_comb_age_changed)
        self.analysis_widget.disable_kausche_outliers_requested.connect(
            self._on_disable_kausche_outliers_requested
        )
        if hasattr(self.analysis_widget, "family_details_changed"):
            self.analysis_widget.family_details_changed.connect(self._on_family_details_changed)
        if hasattr(self.analysis_widget, "p4_style_changed"):
            self.analysis_widget.p4_style_changed.connect(self._on_p4_style_changed)
        self.analysis_widget.set_caste(self.caste)
        self.analysis_widget.set_science_mode(self.science_mode)
        self.analysis_widget.caste_changed.connect(self._on_caste_changed)
        self.analysis_widget.science_mode_changed.connect(self._on_science_mode_changed)
        self.analysis_widget.mating_mode = self.mating_mode
        self.analysis_widget.set_breed_score_mode(self.breed_score_mode, refresh=False)
        if hasattr(self.analysis_widget, "set_p4_style"):
            self.analysis_widget.set_p4_style(self.p4_style)
        self.analysis_widget.save_tps_callback = self._save_tps
        analysis_index = self.tab_widget.addTab(self.analysis_widget, "📊 Анализ")
        self.tab_widget.setTabToolTip(analysis_index, "Анализ результатов")

        # Вкладка графиков
        self.graphs_widget = GraphsWidget()
        self.tab_widget.addTab(self.graphs_widget, "📈 Графики")

        # Вкладка сводной таблицы
        self.batch_widget = BatchResultsWidget()
        self.batch_widget.mating_mode = self.mating_mode
        self.batch_widget.set_breed_score_mode(self.breed_score_mode)
        self.batch_widget.set_refresh_callback(self._refresh_batch_table)
        self.batch_widget.set_pdf_export_callback(self._export_apiary_pdfs)
        self.tab_widget.addTab(self.batch_widget, "📋 Сводная таблица")

        # Вкладка интерпретации
        self.interpretation_widget = InterpretationWidget()
        self.analysis_widget.hindwing_changed.connect(self.interpretation_widget.update_hindwing)
        self.analysis_widget.hindwing_changed.connect(self._save_family_project)
        self.interpretation_widget.mating_mode = self.mating_mode
        self.interpretation_widget.mating_combo.setCurrentIndex(
            self.interpretation_widget.mating_combo.findData(self.mating_mode)
        )
        self.interpretation_widget.set_breed_score_mode(self.breed_score_mode)
        self.interpretation_widget.p4_style = self.p4_style
        self.interpretation_widget.target_breed_changed.connect(self._on_target_breed_changed)
        if hasattr(self.interpretation_widget, "breed_score_mode_changed"):
            self.interpretation_widget.breed_score_mode_changed.connect(self._on_breed_score_mode_changed)
        if hasattr(self.interpretation_widget, "mating_mode_changed"):
            self.interpretation_widget.mating_mode_changed.connect(self._on_mating_mode_changed)
        self.tab_widget.addTab(self.interpretation_widget, "🐝 Интерпретация")

        # Вкладка общей интерпретации (агрегат по всем фото)
        self.global_interpretation_widget = GlobalInterpretationWidget(title="🌐 Общая интерпретация")
        self.global_interpretation_widget.mating_mode = self.mating_mode
        self.global_interpretation_widget.set_breed_score_mode(self.breed_score_mode)
        self.tab_widget.addTab(self.global_interpretation_widget, "🌐 Общая интерпретация")

        # Постоянная вкладка обновления программы (GitHub Releases)
        self.update_tab = self._create_update_tab()
        self.tab_widget.addTab(self.update_tab, "🔄 Обновление")

        try:
            self.apiary_db_widget = ApiaryDbWidget(
                self, access_checker=self._check_apiary_db_access, license_manager=LicenseManager()
            )
        except Exception as exc:
            logging.getLogger(__name__).warning("Не удалось открыть базу пасеки: %s", exc)
            self.apiary_db_widget = None
            db_page = QLabel("Не удалось открыть базу пасеки. Проверьте доступ к папке пользователя.")
            db_page.setWordWrap(True)
        else:
            db_page = self.apiary_db_widget
            db_page.save_current_morphometry_requested.connect(self._save_current_morphometry_to_apiary_db)
            db_page.open_scutum_caliper_requested.connect(self._open_scutum_caliper_dialog)
            db_page.export_passport_360_requested.connect(self._export_breeding_passport_360)
        self.tab_widget.addTab(db_page, "🏡 Пасека и БД")

        self.analysis_widget.set_graphs_widget(self.graphs_widget)
        self._apply_gpt_to_widgets()

        center_layout.addWidget(self.tab_widget)
        self.main_splitter.addWidget(center_widget)

        # ПРАВАЯ ПАНЕЛЬ
        self.right_panel = QWidget()
        right_layout = QVBoxLayout(self.right_panel)
        right_layout.setContentsMargins(5, 5, 5, 5)

        wings_label = QLabel("🦋 Крылья (☑ - учитывать в расчёте)")
        wings_label.setStyleSheet("font-weight: bold;")
        right_layout.addWidget(wings_label)

        self.wings_table = QTableWidget()
        self.wings_table.setColumnCount(4)
        self.wings_table.setHorizontalHeaderLabels(["№", "Порода", "CI", "✓"])
        self.wings_table.verticalHeader().setVisible(False)
        ci_hdr_item = self.wings_table.horizontalHeaderItem(2)
        if ci_hdr_item is not None:
            ci_hdr_item.setToolTip("Кубитальный индекс (CI)")
        wings_hdr = self.wings_table.horizontalHeader()
        wings_hdr.setMinimumSectionSize(28)
        wings_hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        wings_hdr.setSectionResizeMode(1, QHeaderView.Stretch)
        wings_hdr.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        wings_hdr.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.wings_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.wings_table.itemClicked.connect(self._on_wing_selected)
        self.wings_table.itemChanged.connect(self._on_wings_table_item_changed)
        right_layout.addWidget(self.wings_table)

        wing_btns_layout = QHBoxLayout()
        self.btn_delete_wing = QPushButton("🗑 Удалить")
        self.btn_delete_wing.setToolTip("Удалить выбранное крыло со скана (Delete)")
        self.btn_delete_wing.clicked.connect(self._delete_selected_wing)
        wing_btns_layout.addWidget(self.btn_delete_wing)

        self.btn_reset_wing = QPushButton("🔄 Сбросить")
        self.btn_reset_wing.setToolTip("Вернуть точки выбранного крыла к исходным (нейросеть / TPS)")
        self.btn_reset_wing.clicked.connect(self._reset_selected_wing)
        wing_btns_layout.addWidget(self.btn_reset_wing)
        right_layout.addLayout(wing_btns_layout)

        # Схема точек крыла (1-8) для пасечника
        self.wing_guide_group = QGroupBox("📌 Схема точек крыла (1-8)")
        wg_layout = QVBoxLayout(self.wing_guide_group)
        wg_layout.setContentsMargins(4, 6, 4, 4)
        self.wing_guide = WingGuideWidget(self)
        wg_layout.addWidget(self.wing_guide)
        right_layout.addWidget(self.wing_guide_group)

        # Группа вспомогательных элементов
        auxiliary_group = QGroupBox("🔧 Отображение на скане")
        aux_layout = QVBoxLayout(auxiliary_group)
        aux_layout.setContentsMargins(6, 4, 6, 4)

        self.chk_bbox = QCheckBox("🟠 Рамки крыльев")
        self.chk_bbox.setToolTip("Показывать рамки обнаруженных крыльев на скане")
        self.chk_bbox.setChecked(False)
        self.chk_bbox.toggled.connect(lambda checked: self._on_display_toggle(checked))
        aux_layout.addWidget(self.chk_bbox)

        self.chk_measurement = QCheckBox("📏 Линии промеров")
        self.chk_measurement.setToolTip("Показывать линии промеров индексов крыла на скане")
        self.chk_measurement.setChecked(False)
        self.chk_measurement.toggled.connect(lambda checked: self._on_display_toggle(checked))
        aux_layout.addWidget(self.chk_measurement)

        self.chk_gt = QCheckBox("🟢 Исходные точки из файла (TPS)")
        self.chk_gt.setToolTip("Показать исходные эталонные точки из файла TPS")
        self.chk_gt.setChecked(False)
        self.chk_gt.toggled.connect(lambda checked: self._on_display_toggle(checked))
        aux_layout.addWidget(self.chk_gt)

        right_layout.addWidget(auxiliary_group)

        # Группа экспертного отображения моделей (скрыта по умолчанию)
        self.display_group = QGroupBox("👁 Сравнение моделей (эксперт)")
        display_layout = QVBoxLayout(self.display_group)

        self.chk_yolo_raw = QCheckBox("🔴 Модель 1 (YOLO)")
        self.chk_yolo_raw.setChecked(False)
        self.chk_yolo_raw.toggled.connect(lambda checked: self._on_display_toggle(checked))
        display_layout.addWidget(self.chk_yolo_raw)

        self.chk_stage1 = QCheckBox("🔵 Модель 2 (Stage1)")
        self.chk_stage1.setChecked(False)
        self.chk_stage1.toggled.connect(lambda checked: self._on_display_toggle(checked))
        display_layout.addWidget(self.chk_stage1)

        self.chk_stage2 = QCheckBox("🟣 Модель 2 с уточнением")
        self.chk_stage2.setChecked(False)
        self.chk_stage2.toggled.connect(lambda checked: self._on_display_toggle(checked))
        display_layout.addWidget(self.chk_stage2)

        self.display_group.setVisible(False)
        right_layout.addWidget(self.display_group)

        # Группа выбора модели точек (скрыта по умолчанию, доступна в экспертном режиме)
        self.point_selection_group = QGroupBox("Модель точек")
        sel_layout = QGridLayout(self.point_selection_group)
        sel_layout.setSpacing(2)

        sel_layout.addWidget(QLabel("#"), 0, 0)

        btn_all_yolo = QPushButton("🔴")
        btn_all_yolo.setToolTip("Переключить все точки на YOLO")
        btn_all_yolo.setMaximumWidth(30)
        btn_all_yolo.clicked.connect(lambda: self._set_all_points_model('yolo'))
        sel_layout.addWidget(btn_all_yolo, 0, 1)

        btn_all_stage1 = QPushButton("🔵")
        btn_all_stage1.setToolTip("Переключить все точки на Stage1")
        btn_all_stage1.setMaximumWidth(30)
        btn_all_stage1.clicked.connect(lambda: self._set_all_points_model('stage1'))
        sel_layout.addWidget(btn_all_stage1, 0, 2)

        btn_all_stage2 = QPushButton("🟣")
        btn_all_stage2.setToolTip("Переключить все точки на Stage2")
        btn_all_stage2.setMaximumWidth(30)
        btn_all_stage2.clicked.connect(lambda: self._set_all_points_model('stage2'))
        sel_layout.addWidget(btn_all_stage2, 0, 3)

        self.point_model_groups: List[QButtonGroup] = []
        for idx in range(NUM_POINTS):
            lbl = QLabel(str(idx + 1))
            sel_layout.addWidget(lbl, idx + 1, 0)

            group = QButtonGroup(self)

            rb_yolo = QRadioButton()
            rb_yolo.setProperty('model_type', 'yolo')
            rb_yolo.setProperty('point_idx', idx)
            group.addButton(rb_yolo)
            sel_layout.addWidget(rb_yolo, idx + 1, 1)

            rb_stage1 = QRadioButton()
            rb_stage1.setProperty('model_type', 'stage1')
            rb_stage1.setProperty('point_idx', idx)
            group.addButton(rb_stage1)
            sel_layout.addWidget(rb_stage1, idx + 1, 2)

            rb_stage2 = QRadioButton()
            rb_stage2.setProperty('model_type', 'stage2')
            rb_stage2.setProperty('point_idx', idx)
            group.addButton(rb_stage2)
            sel_layout.addWidget(rb_stage2, idx + 1, 3)

            rb_yolo.setChecked(True)
            group.buttonClicked.connect(self._on_point_model_changed)
            self.point_model_groups.append(group)

        actions_layout = QHBoxLayout()
        actions_layout.setSpacing(4)
        btn_apply_current = QPushButton("К фото")
        btn_apply_current.setToolTip("Применить выбор моделей точек ко всем крыльям текущего фото")
        btn_apply_current.setMaximumWidth(70)
        btn_apply_current.setMinimumHeight(22)
        btn_apply_current.clicked.connect(lambda: self._apply_point_selection(scope="current"))
        actions_layout.addWidget(btn_apply_current)

        btn_apply_all = QPushButton("Ко всем")
        btn_apply_all.setToolTip("Применить выбор моделей точек ко всем открытым фото")
        btn_apply_all.setMaximumWidth(70)
        btn_apply_all.setMinimumHeight(22)
        btn_apply_all.clicked.connect(lambda: self._apply_point_selection(scope="all"))
        actions_layout.addWidget(btn_apply_all)

        sel_layout.addLayout(actions_layout, NUM_POINTS + 2, 1, 1, 3)
        self.point_selection_group.setVisible(False)
        right_layout.addWidget(self.point_selection_group)

        right_layout.addStretch()

        right_content = self.right_panel
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setWidget(right_content)
        right_scroll.setMinimumWidth(295)
        right_scroll.setMaximumWidth(375)
        self.right_panel = right_scroll
        self.main_splitter.addWidget(self.right_panel)

        self.main_splitter.setSizes([180, 920, 300])
        self._saved_splitter_sizes = self.main_splitter.sizes()
        if len(self._saved_splitter_sizes) >= 1:
            self._saved_left_size = self._saved_splitter_sizes[0]
        if len(self._saved_splitter_sizes) >= 3:
            self._saved_right_size = self._saved_splitter_sizes[2]

        self.tab_widget.currentChanged.connect(self._on_tab_changed)
        self.right_panel.setVisible(True)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.statusBar().addPermanentWidget(self.progress_bar)

        self.lbl_hardware_status = QLabel()
        self.lbl_hardware_status.setMinimumWidth(0)
        self.lbl_hardware_status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.lbl_hardware_status.setStyleSheet(
            "color: #1864ab; font-weight: bold; padding: 0 8px;"
        )
        self._update_hardware_status_label()
        self.statusBar().addPermanentWidget(self.lbl_hardware_status)

    def _setup_menu(self):
        """Настройка меню"""
        menubar = self.menuBar()

        file_menu = menubar.addMenu("Файл")
        file_menu.addAction("📂 Открыть скан/фото...", self._open_files, "Ctrl+O")
        file_menu.addAction("📁 Открыть папку со сканами...", self._open_folder, "Ctrl+Shift+O")
        file_menu.addSeparator()
        file_menu.addAction("❌ Убрать текущий файл из списка", self._remove_current_file, "Ctrl+W")
        file_menu.addAction("🧹 Очистить список файлов", self._clear_file_list, "Ctrl+Shift+W")
        file_menu.addSeparator()
        file_menu.addAction("💾 Сохранить TPS", self._save_current, "Ctrl+S")
        file_menu.addAction("💾 Сохранить все TPS", self._save_all)
        self.act_reprocess_fresh = file_menu.addAction(
            "🔄 Забыть .tps и распознать с нуля", self._reprocess_from_scratch,
        )
        file_menu.addSeparator()
        self.act_import_aek = file_menu.addAction(
            "📂 Импорт разметки .aek (Порода пчел)...",
            self._import_aek_action,
        )
        self.act_export_aek = file_menu.addAction(
            "💾 Экспорт в .aek (Порода пчел)...",
            self._export_aek_action,
        )
        file_menu.addSeparator()
        file_menu.addAction("📄 Сохранить PDF-Паспорт семьи...", self._export_pdf, "Ctrl+P")
        file_menu.addAction("📊 Экспорт в Excel...", self._export_excel)
        file_menu.addSeparator()
        file_menu.addAction("Выход", self.close)

        edit_menu = menubar.addMenu("Правка")
        edit_menu.addAction("Отменить изменение", self._undo_edit, "Ctrl+Z")
        redo_action = edit_menu.addAction("Повторить изменение", self._redo_edit)
        redo_action.setShortcuts([QKeySequence("Ctrl+Y"), QKeySequence("Ctrl+Shift+Z")])
        edit_menu.addAction("Сбросить точки выбранного крыла", self._reset_selected_wing)
        edit_menu.addAction("Удалить крыло", self._delete_selected_wing, "Delete")
        edit_menu.addSeparator()
        edit_menu.addAction("↺ Повернуть скан на 90° влево", self._rotate_current_image_ccw, "Ctrl+Shift+R")
        edit_menu.addAction("↻ Повернуть скан на 90° вправо", self._rotate_current_image_cw, "Ctrl+R")
        edit_menu.addAction("🔄 Повернуть скан на 180°", self._rotate_current_image_180)
        edit_menu.addAction("↔ Отразить скан по горизонтали", self._flip_current_image_h)
        edit_menu.addSeparator()
        edit_menu.addAction(
            "✂ Разбить скан на семьи (Ножницы)",
            lambda: self._set_edit_mode(EditMode.SPLIT),
        )

        view_menu = menubar.addMenu("Вид")
        view_menu.addAction("Увеличить", lambda: self._zoom(1.25))
        view_menu.addAction("Уменьшить", lambda: self._zoom(0.8))
        view_menu.addAction("По размеру", self._fit_view)
        view_menu.addAction("1:1", self._zoom_100)
        view_menu.addSeparator()
        view_menu.addAction("Настройки точек...", self._show_point_settings)
        view_menu.addSeparator()
        self.act_expert_mode = QAction("🔬 Режим сравнения моделей (экспертный)", self)
        self.act_expert_mode.setCheckable(True)
        self.act_expert_mode.setChecked(False)
        self.act_expert_mode.toggled.connect(self._toggle_expert_mode)
        view_menu.addAction(self.act_expert_mode)
        view_menu.addAction("📚 Эталоны пород (просмотр и редактирование)...", self._show_breed_standards)
        view_menu.addAction("🤖 ИИ-расшифровка (настройки)...", self._show_gpt_settings)

        tools_menu = menubar.addMenu("Инструменты")
        precision = tools_menu.addAction("Дополнительное уточнение точек")
        precision.setCheckable(True)
        precision.setChecked(self.local_refinement)
        precision.setStatusTip(
            "При следующем распознавании проверить форму крыла и уточнить положение всех восьми точек. "
            "Снимите галочку для возврата к способу версии 2.8.5."
        )
        precision.toggled.connect(self._on_local_refinement_changed)
        tools_menu.addSeparator()
        tools_menu.addAction("Сравнить пробы одной семьи...", self._compare_family_samples)
        tools_menu.addAction("Сравнить с авторазметкой...", self._compare_automatic_points)
        tools_menu.addAction("Сохранить проверенные точки...", self._save_reviewed_points)
        tools_menu.addAction("Скутум-калибр матки...", lambda: self._open_scutum_caliper_dialog())
        tools_menu.addAction("Импорт 19 точек (TPS / IdentiFly / DrawWing)...", self._import_19pt_action)
        tools_menu.addAction("Экспорт 19 точек (IdentiFly CSV / DrawWing / TPS19)...", self._export_19pt_action)
        tools_menu.addAction("Тариф и лицензия (Free / Pro / Lab)...", self._open_license_dialog)

        help_menu = menubar.addMenu("Справка")
        help_menu.addAction("❓ Памятка пчеловода (Как пользоваться)", self._show_beekeeper_guide, "F1")
        help_menu.addAction("📂 Открыть папку с журналом (логами)", self._open_logs_folder)
        help_menu.addSeparator()
        help_menu.addAction("Проверить обновление", lambda: self._check_for_updates(manual=True))
        help_menu.addSeparator()
        help_menu.addAction("О программе", self._show_about)

    def _setup_toolbar(self):
        """Настройка двух компактных панелей инструментов"""
        toolbar_top = QToolBar("Файлы и анализ")
        toolbar_top.setMovable(False)
        self.addToolBar(toolbar_top)

        act_open = toolbar_top.addAction("📂 Открыть", self._open_files)
        act_open.setToolTip("Открыть скан или фото крыльев (Ctrl+O)")
        act_folder = toolbar_top.addAction("📁 Папка", self._open_folder)
        act_folder.setToolTip("Открыть папку со сканами крыльев (Ctrl+Shift+O)")
        toolbar_top.addSeparator()

        act_prev = toolbar_top.addAction("◀", self._prev_file)
        act_prev.setToolTip("Предыдущий файл (PageUp)")
        act_next = toolbar_top.addAction("▶", self._next_file)
        act_next.setToolTip("Следующий файл (PageDown)")
        toolbar_top.addSeparator()

        self.act_process = toolbar_top.addAction("⚡ Обработать", self._process_smart)
        self.act_process.setToolTip(
            "Запустить распознавание крыльев нейросетью для текущего файла "
            "(или сразу для всех файлов, отмеченных галочками ✓ в списке слева; кнопка ✓ отметит всю папку)"
        )
        toolbar_top.addAction("💾 Сохранить", self._save_current)
        toolbar_top.addAction("📄 PDF-Паспорт", self._export_pdf)
        act_help = toolbar_top.addAction("❓ Помощь", self._show_beekeeper_guide)
        act_help.setToolTip("Памятка пчеловода: как пользоваться программой (F1)")

        act_minimap = toolbar_top.addAction("🗺 Обзор", self._toggle_minimap)
        act_minimap.setToolTip("Показать/скрыть миникарту навигации (M)")
        act_minimap.setShortcut("M")

        toolbar_top.addSeparator()
        toolbar_top.addAction("⬅ панель", self._toggle_left_panel)
        toolbar_top.addAction("панель ➡", self._toggle_right_panel)

        top_spacer = QWidget()
        top_spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        toolbar_top.addWidget(top_spacer)

        self.chk_single_wing = QCheckBox("🔗 Объединить в 1 семью")
        self.chk_single_wing.setToolTip(
            "Объединить несколько сканов одной семьи или одиночные фото с микроскопа в одну общую пробу.\n"
            "Если слева отмечены галочками ✓ нужные файлы - объединяются только они;\n"
            "если галочки не стоят - объединяются все открытые файлы."
        )
        self.chk_single_wing.setChecked(False)
        self.chk_single_wing.toggled.connect(self._toggle_single_wing_mode)
        toolbar_top.addWidget(self.chk_single_wing)

        self.addToolBarBreak()

        toolbar_canvas = QToolBar("Инструменты холста")
        toolbar_canvas.setMovable(False)
        self.addToolBar(toolbar_canvas)

        self.act_mode_view = QAction("👆 Просмотр", self)
        self.act_mode_view.setCheckable(True)
        self.act_mode_view.setChecked(True)
        self.act_mode_view.triggered.connect(lambda: self._set_edit_mode(EditMode.VIEW))
        toolbar_canvas.addAction(self.act_mode_view)

        self.act_mode_edit = QAction("✎ Редакт.", self)
        self.act_mode_edit.setCheckable(True)
        self.act_mode_edit.triggered.connect(lambda: self._set_edit_mode(EditMode.EDIT))
        toolbar_canvas.addAction(self.act_mode_edit)

        self.act_mode_add = QAction("➕ Поставить точки", self)
        self.act_mode_add.setCheckable(True)
        self.act_mode_add.setToolTip("Поставить 8 точек на крыле вручную кликами мыши (A)")
        self.act_mode_add.triggered.connect(lambda: self._set_edit_mode(EditMode.ADD))
        toolbar_canvas.addAction(self.act_mode_add)

        self.act_mode_bbox = QAction("⬜ Рамка", self)
        self.act_mode_bbox.setCheckable(True)
        self.act_mode_bbox.setToolTip(
            "Обвести ОДНО пропущенное крыло для распознавания 8 точек (B). "
            "Для разбивки листа с несколькими семьями используйте «✂ Ножницы» (C)."
        )
        self.act_mode_bbox.triggered.connect(lambda: self._set_edit_mode(EditMode.BBOX))
        toolbar_canvas.addAction(self.act_mode_bbox)

        toolbar_canvas.addSeparator()
        toolbar_canvas.addAction("🔍+", lambda: self._zoom(1.25))
        toolbar_canvas.addAction("🔍-", lambda: self._zoom(0.8))
        toolbar_canvas.addSeparator()

        act_rot_ccw = toolbar_canvas.addAction("↺ -90°", self._rotate_current_image_ccw)
        act_rot_ccw.setToolTip("Повернуть текущий скан на 90° влево (против часовой стрелки, Ctrl+Shift+R)")
        act_rot90 = toolbar_canvas.addAction("↻ 90°", self._rotate_current_image_cw)
        act_rot90.setToolTip("Повернуть текущий скан на 90° вправо (по часовой стрелке, Ctrl+R)")
        act_rot180 = toolbar_canvas.addAction("🔄 180°", self._rotate_current_image_180)
        act_rot180.setToolTip("Развернуть текущий скан на 180° (если крылья отсканированы вверх ногами или влево)")
        act_flip = toolbar_canvas.addAction("↔ Отразить", self._flip_current_image_h)
        act_flip.setToolTip("Зеркально отразить текущий скан по горизонтали")

        self.act_mode_split = QAction("✂ Ножницы", self)
        self.act_mode_split.setCheckable(True)
        self.act_mode_split.setToolTip(
            "Разбить общий скан (5-10 семей на одном листе) на отдельные файлы семей прямо в программе (C)"
        )
        self.act_mode_split.triggered.connect(lambda: self._set_edit_mode(EditMode.SPLIT))
        toolbar_canvas.addAction(self.act_mode_split)

        bottom_spacer = QWidget()
        bottom_spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        toolbar_canvas.addWidget(bottom_spacer)

        lbl_power = QLabel(" Мощность: ")
        lbl_power.setStyleSheet("font-weight: bold; color: #222222;")
        toolbar_canvas.addWidget(lbl_power)

        self.combo_power_mode = QComboBox()
        self.combo_power_mode.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        compact_power_labels = {
            "auto": "🚀 Авто (рекомендуется)",
            "ultra_quality": "🎯 Макс. точность (дольше)",
            "turbo_speed": "⚡ Быстро",
            "eco": "🍃 Экономный (слабый ПК)",
        }
        power_mode_tooltips = {
            "auto": "Программа сама подбирает лучший баланс скорости и точности под ваш компьютер.",
            "ultra_quality": "Максимальная точность расстановки точек (дополнительная проверка каждого крыла, работает дольше).",
            "turbo_speed": "Ускоренная обработка больших папок со сканами при хорошей точности.",
            "eco": "Бережный режим для слабых ноутбуков и ПК с небольшим объёмом памяти.",
        }
        for mode_key, mode_label in POWER_MODES.items():
            short_label = compact_power_labels.get(mode_key, mode_label)
            tip_text = power_mode_tooltips.get(mode_key, mode_label)
            self.combo_power_mode.addItem(short_label, mode_key)
            self.combo_power_mode.setItemData(self.combo_power_mode.count() - 1, tip_text, Qt.ToolTipRole)
        self.combo_power_mode.setCurrentIndex(max(0, self.combo_power_mode.findData(self.compute_profile.mode)))
        self.combo_power_mode.setToolTip(self.compute_profile.detailed_tooltip_ru())
        self.combo_power_mode.currentIndexChanged.connect(self._on_power_mode_changed)
        toolbar_canvas.addWidget(self.combo_power_mode)

    def _on_local_refinement_changed(self, enabled: bool):
        self.local_refinement = enabled
        self._save_calc_prefs()
        mode = "с дополнительным уточнением точек" if enabled else "по способу версии 2.8.5"
        self.statusBar().showMessage(
            f"Следующее распознавание пройдёт {mode}. Текущие точки не изменились.", 7000
        )

    def _on_power_mode_changed(self, idx: int):
        mode_key = self.combo_power_mode.itemData(idx) or "auto"
        self.compute_profile = HardwareProfiler.apply_profile(mode_key)
        self._save_calc_prefs()
        self.combo_power_mode.setToolTip(self.compute_profile.detailed_tooltip_ru())
        self._update_hardware_status_label()
        self.statusBar().showMessage(
            f"Активирован режим: {self.compute_profile.status_bar_text()}"
        )

    def _update_hardware_status_label(self):
        if hasattr(self, "lbl_hardware_status") and self.lbl_hardware_status is not None:
            self.lbl_hardware_status.setText(self.compute_profile.status_bar_text())
            self.lbl_hardware_status.setToolTip(self.compute_profile.detailed_tooltip_ru())

    def _apply_screen_adaptation(self):
        """
        Адаптация геометрии окна, ширины боковых панелей и шрифта под разрешение монитора -
        от маленьких ноутбуков (1366x768) до сверхшироких экранов 5K2K (5160x2160 @ 165 Гц).
        """
        try:
            screen = QApplication.primaryScreen()
            if screen is None:
                return
            geom = screen.availableGeometry()
            sw, sh = geom.width(), geom.height()
            if sw <= 0 or sh <= 0:
                return

            if sw >= 4400 or sh >= 2000:
                # Сверхширокие и 5K2K экраны (например, 5160x2160)
                self._ui_font_px = 15
                win_w = min(int(sw * 0.86), 3840)
                win_h = min(int(sh * 0.88), 1920)
                left_w, right_min, right_max = 300, 380, 480
            elif sw >= 3000 or sh >= 1500:
                # 4K / UWQHD (3440x1440, 3840x2160)
                self._ui_font_px = 14
                win_w = min(int(sw * 0.88), 3100)
                win_h = min(int(sh * 0.88), 1650)
                left_w, right_min, right_max = 260, 340, 430
            elif sw <= 1440 or sh <= 850:
                # Компактные ноутбуки (1366x768, 1440x900)
                self._ui_font_px = 12
                win_w = max(1024, int(sw * 0.96))
                win_h = max(680, int(sh * 0.94))
                left_w, right_min, right_max = 175, 255, 315
            else:
                # Стандартные FullHD / QHD (1920x1080, 2560x1440)
                self._ui_font_px = 13
                win_w = min(int(sw * 0.90), 2100)
                win_h = min(int(sh * 0.90), 1250)
                left_w, right_min, right_max = 220, 300, 385

            self.resize(win_w, win_h)
            self.left_panel.setMaximumWidth(left_w + 40)
            self.right_panel.setMinimumWidth(right_min)
            self.right_panel.setMaximumWidth(right_max)
            center_w = max(600, win_w - left_w - right_min)
            self.main_splitter.setSizes([left_w, center_w, right_min])
            self._saved_splitter_sizes = self.main_splitter.sizes()
            self._saved_left_size = left_w
            self._saved_right_size = right_min
        except Exception:
            pass

    def _setup_shortcuts(self):
        """Настройка горячих клавиш"""
        QShortcut(QKeySequence("V"), self, lambda: self._set_edit_mode(EditMode.VIEW))
        QShortcut(QKeySequence("E"), self, lambda: self._set_edit_mode(EditMode.EDIT))
        QShortcut(QKeySequence("A"), self, lambda: self._set_edit_mode(EditMode.ADD))
        QShortcut(QKeySequence("B"), self, lambda: self._set_edit_mode(EditMode.BBOX))
        QShortcut(QKeySequence("C"), self, lambda: self._set_edit_mode(EditMode.SPLIT))
        QShortcut(QKeySequence("Space"), self, self._on_space_shortcut)
        QShortcut(QKeySequence("PageUp"), self, self._prev_file)
        QShortcut(QKeySequence("PageDown"), self, self._next_file)
        QShortcut(QKeySequence("Escape"), self, self._cancel_action)
        QShortcut(QKeySequence("F"), self, self._fit_view)

    def _on_space_shortcut(self):
        """Пробел: постановка точки/рамки в режимах ADD/BBOX/SPLIT, иначе запуск распознавания."""
        if self.tab_widget.currentIndex() != 0:
            return
        if self.edit_mode in (EditMode.ADD, EditMode.BBOX, EditMode.SPLIT):
            if hasattr(self.view, "trigger_keyboard_place"):
                self.view.trigger_keyboard_place()
            return
        self._process_smart()

    def _toggle_expert_mode(self, checked: bool):
        self.expert_mode = bool(checked)
        self.display_group.setVisible(self.expert_mode)
        self.point_selection_group.setVisible(self.expert_mode)

    def _show_beekeeper_guide(self):
        dlg = BeekeeperGuideDialog(self)
        dlg.exec_()

    @staticmethod
    def _get_logs_dir() -> Path:
        """Путь к папке журнала работы программы (neurowings.log)."""
        base = os.getenv("LOCALAPPDATA") or str(Path.home() / ".local" / "state")
        return Path(base) / "NeuroWings"

    def _open_logs_folder(self):
        """Открыть папку с файлом журнала neurowings.log в проводнике в 1 клик."""
        log_dir = self._get_logs_dir()
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            opened = QDesktopServices.openUrl(QUrl.fromLocalFile(str(log_dir)))
        except Exception:
            opened = False
        if opened:
            self.statusBar().showMessage(f"📂 Папка с журналом открыта: {log_dir}", 6000)
        else:
            QMessageBox.information(
                self,
                "Папка журнала (логов)",
                f"Файл журнала neurowings.log находится в папке:\n{log_dir}",
            )

    def _show_empty_canvas_hint(self):
        """Показать дружелюбную подсказку на пустом холсте."""
        if self.current_image is not None:
            return
        if hasattr(self, "view") and hasattr(self.view, "cancel_drawing"):
            self.view.cancel_drawing()
        self.pixmap_items.clear()
        self.pixmap_item = None
        self.point_items.clear()
        self.wing_labels.clear()
        self.bbox_items.clear()
        self.measurement_lines.clear()
        self.split_region_items.clear()
        self.temp_add_items.clear()
        self.scene.clear()
        text_item = QGraphicsTextItem()
        text_item.setHtml(
            "<div style='background-color:#ffffff; border:2px dashed #74c0fc; border-radius:12px; "
            "padding:24px; text-align:center; color:#1864ab; font-family:Arial;'>"
            "<h2 style='margin:0 0 10px 0;'>🐝 Добро пожаловать в «НейроКрылья»!</h2>"
            "<p style='font-size:15px; color:#222222;'>"
            "📂 Нажмите <b>«Открыть скан/фото»</b> (или <b>«Открыть папку»</b>) на верхней панели<br>"
            "или просто <b>перетащите изображение крыльев мышкой</b> прямо в это окно."
            "</p>"
            "<p style='font-size:13px; color:#495057;'>"
            "Поддерживаются форматы: <b>JPG, PNG, TIF, TIFF, BMP, WEBP</b> + файлы разметки <b>TPS</b>.<br>"
            "После загрузки нажмите <b>«⚡ Обработать»</b> (или клавишу <b>Пробел</b>)."
            "</p></div>"
        )
        text_item.setTextWidth(620)
        self.scene.addItem(text_item)
        self.scene.setSceneRect(text_item.boundingRect().adjusted(-40, -40, 40, 40))

    # --- Drag & Drop ---
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                p = Path(url.toLocalFile())
                if (
                    p.is_dir()
                    or p.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS
                    or p.suffix.lower() in (".tps", ".aek")
                ):
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event):
        if not event.mimeData().hasUrls():
            return
        paths = [Path(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()]
        if not paths:
            return
        folders = [p for p in paths if p.is_dir()]
        if folders:
            self._set_current_folder(folders[0])
            self._load_folder()
            event.acceptProposedAction()
            return

        img_files = []
        aek_files = []
        for p in paths:
            if p.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS and p.exists():
                img_files.append(p)
            elif p.suffix.lower() == ".aek" and p.exists():
                aek_files.append(p)
            elif p.suffix.lower() == ".tps" and p.exists():
                scan = find_image_for_tps(p)
                if scan is not None:
                    img_files.append(scan)
        if img_files:
            self._set_current_folder(img_files[0].parent)
            self._load_file_paths(img_files)
        for aek_p in aek_files:
            self.import_aek_file(aek_p, interactive=True)
        if img_files or aek_files:
            event.acceptProposedAction()

    def _on_tab_changed(self, index):
        """Обработка смены вкладки"""
        total = sum(self.main_splitter.sizes()) or (self._saved_left_size + 900 + self._saved_right_size)
        if index == 0:
            left_size = 0 if self.left_collapsed else self._saved_left_size
            right_size = 0 if self.right_collapsed else self._saved_right_size
            center_size = max(0, total - left_size - right_size)
            self.left_panel.setVisible(not self.left_collapsed)
            self.right_panel.setVisible(not self.right_collapsed)
            self.main_splitter.setSizes([left_size, center_size, right_size])
        else:
            left_size = 0 if self.left_collapsed else self._saved_left_size
            center_size = max(0, total - left_size)
            self.left_panel.setVisible(not self.left_collapsed)
            self.right_panel.setVisible(False)
            self.main_splitter.setSizes([left_size, center_size, 0])

        current_w = self.tab_widget.widget(index)
        if current_w is self.apiary_db_widget and current_w is not None:
            self._check_apiary_db_access()
        if current_w is self.graphs_widget:
            self._sync_graphs_export_context()
            self.graphs_widget.flush_pending()
        elif current_w is self.global_interpretation_widget:
            self._update_global_interpretation(force=True)

    def _load_calc_prefs_dict(self) -> dict:
        try:
            if self._calc_prefs_path.exists():
                data = json.loads(self._calc_prefs_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        except Exception:
            pass
        return {}

    def _save_calc_prefs(self) -> None:
        try:
            # В этом же файле хранятся данные объединённых семей.
            with _MERGED_CACHE_LOCK:
                payload = _read_calc_prefs(self._calc_prefs_path)
                payload["breed_score_mode"] = self.breed_score_mode
                payload["p4_style"] = self.p4_style
                if self.current_folder is not None and self.current_folder.is_dir():
                    payload["last_folder"] = str(self.current_folder)
                payload["mating_mode"] = self.mating_mode
                payload["caste"] = self.caste
                payload["science_mode"] = self.science_mode
                payload["power_mode"] = self.compute_profile.mode
                payload["local_refinement"] = self.local_refinement
                data = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
                _write_atomic(self._calc_prefs_path, data)
        except (OSError, ValueError):
            self.statusBar().showMessage("Не удалось сохранить настройки. Прежний файл оставлен без изменений.")

    def _load_last_folder(self) -> Optional[Path]:
        """Восстановить последнюю открытую папку между запусками программы."""
        raw = str(self._load_calc_prefs_dict().get("last_folder") or "").strip()
        if raw:
            try:
                p = Path(raw)
                if p.is_dir():
                    return p
            except Exception:
                pass
        return None

    def _get_start_folder(self) -> Path:
        """Вернуть актуальную стартовую папку для всех диалогов открытия/выбора."""
        cur = getattr(self, "current_folder", None)
        if cur is not None:
            try:
                p = Path(cur)
                if p.is_dir():
                    return p
            except Exception:
                pass
        restored = self._load_last_folder()
        if restored is not None:
            self.current_folder = restored
            return restored
        return Path.home()

    def _set_current_folder(self, folder: Optional[Path]) -> None:
        """Запомнить рабочую папку в текущем сеансе и сохранить её на диск между запусками."""
        if folder is None:
            return
        try:
            p = Path(folder)
            if p.is_file():
                p = p.parent
            if p.is_dir():
                self.current_folder = p
                self._save_calc_prefs()
        except Exception:
            pass

    def _get_dialog_dir(self) -> Path:
        return self._get_start_folder()

    def _remember_dialog_dir(self, folder: Path) -> None:
        self._set_current_folder(folder)

    def _load_breed_score_mode(self) -> str:
        return normalize_breed_score_mode(self._load_calc_prefs_dict().get("breed_score_mode"))

    def _save_breed_score_mode(self) -> None:
        self._save_calc_prefs()

    def _load_p4_style(self) -> str:
        return normalize_p4_style(self._load_calc_prefs_dict().get("p4_style"))

    def _check_scan_version(self, image: ImageData) -> bool:
        try:
            if scan_unchanged(image):
                return True
        except OSError:
            pass
        self.statusBar().showMessage(
            f"Скан «{image.path.name}» изменился или недоступен. Данные не записаны. Откройте скан заново.",
            15000,
        )
        return False

    def _save_family_project(self, image: ImageData) -> None:
        if not self._check_scan_version(image):
            return
        standalone_tps = image.path.suffix.lower() == ".tps"
        try:
            if image.measurement_source is not None:
                if not save_imported_measurements(image):
                    self.statusBar().showMessage("Исходный файл изменился. Замеры сохранены только в этом сеансе.")
                return
            if image.ignore_external_tps:
                # Новые крылья не соответствуют разметке на диске, даже после сохранения копии.
                self.statusBar().showMessage("Изменения пока только в окне. Для записи нажмите «Сохранить TPS».")
                return
            if _coordinates_only(image.path) and not standalone_tps:
                return
            existing = image.path if standalone_tps else self._find_tps_for_image(image.path)
            tps = existing or neighboring_tps_path(image.path)
            if standalone_tps or self._is_foreign_tps(image, existing):
                if not save_project(image, tps, external=True):
                    self.statusBar().showMessage("Разметка изменилась на диске. Настройки крыльев сохранены в этом сеансе.")
            else:
                save_project(image, tps)
        except FileExistsError as exc:
            self.statusBar().showMessage(str(exc))
        except (OSError, ValueError):
            self.statusBar().showMessage("Не удалось сохранить настройки пробы на диск.")

    def _on_family_details_changed(self, apiary: str, notes: str):
        if self.single_wing_mode:
            self._set_merged_family_meta(apiary=apiary, notes=notes)
        elif self.current_image:
            self.current_image.apiary, self.current_image.notes = apiary, notes
            self._save_family_project(self.current_image)
        self._update_batch_widget()
        self._update_interpretation_widgets()

    def _on_queen_number_changed(self, queen_num: str):
        cleaned = (queen_num or "").strip()
        if self.single_wing_mode:
            self._set_merged_family_meta(queen_number=cleaned)
        elif self.current_image is not None:
            self.current_image.queen_number = cleaned
            self._save_family_project(self.current_image)
        self._update_batch_widget()

    def _on_tergite_color_changed(self, tergite_val: str):
        cleaned = (tergite_val or "").strip()
        if self.single_wing_mode:
            self._set_merged_family_meta(tergite_color=cleaned)
        elif self.current_image is not None:
            self.current_image.tergite_color = cleaned
            self._save_family_project(self.current_image)
        self._update_batch_widget()
        self._update_interpretation_widgets()

    def _on_comb_age_changed(self, value: str):
        age = (value or "").strip()
        if self.single_wing_mode:
            self._set_merged_family_meta(comb_age=age)
        elif self.current_image is not None:
            self.current_image.comb_age = age
            self._save_family_project(self.current_image)
        self._update_analysis_widget()
        self._update_interpretation_widgets()
        self._update_batch_widget()

    def _get_merged_family_meta(self) -> dict:
        return {field: getattr(self, f"_merged_{field}") for field in FAMILY_FIELDS}

    def _set_merged_family_meta(self, **fields):
        if self._merged_paths_key is None:
            self._collect_merged_colony()
        for field, value in fields.items():
            setattr(self, f"_merged_{field}", value)
        for widget in (self.analysis_widget, self.interpretation_widget):
            if isinstance(widget.aggregate_meta, dict):
                widget.aggregate_meta.update(fields)
        if self._merged_paths_key is not None:
            if not save_merged_meta_cache(self._merged_paths_key, self._get_merged_family_meta()):
                self.statusBar().showMessage("Не удалось сохранить данные объединённой семьи на диск.")

    def _on_p4_style_changed(self, style: str):
        norm = normalize_p4_style(style)
        self.p4_style = norm
        self._save_calc_prefs()
        if hasattr(self, "analysis_widget") and hasattr(self.analysis_widget, "set_p4_style"):
            self.analysis_widget.set_p4_style(norm)
        if hasattr(self, "interpretation_widget"):
            self.interpretation_widget.p4_style = norm

        total_updated = 0
        for img in self.images.values():
            if img and img.wings and hasattr(img, "apply_p4_style_all_wings"):
                previous_auto = getattr(img, "_unsaved_auto_state", None)
                untouched = previous_auto is not None and previous_auto == self._recognition_state(img)
                updated = img.apply_p4_style_all_wings(norm)
                if updated > 0:
                    total_updated += updated
                    img.is_modified = True
                    saved = self._auto_save_tps(img)
                    if untouched:
                        img._unsaved_auto_state = None if saved else self._recognition_state(img)

        self._update_wings_table()
        self._update_display()
        self._update_analysis_widget()
        self._update_batch_widget()
        self._update_interpretation_widgets()
        label = P4_STYLE_LABELS.get(norm, norm)
        if total_updated > 0:
            self.statusBar().showMessage(
                f"🎯 Точка 4 ({label}): пересчитано автоматических крыльев - {total_updated}",
                4500,
            )
        else:
            self.statusBar().showMessage(
                f"🎯 Точка 4 переключена: {label} (применится к автоматическому распознаванию; ручные и .tps не затронуты)",
                5000,
            )

    def _show_breed_standards(self):
        """Открыть справочник и редактор эталонов пород с пересчётом всех вкладок."""
        from .breed_standards_dialog import BreedStandardsDialog

        dlg = BreedStandardsDialog(self)
        if dlg.exec_() == QDialog.Accepted and dlg.did_change:
            for img in self.images.values():
                if img and img.wings:
                    if hasattr(img, "reidentify_all_wings"):
                        img.reidentify_all_wings()
                    else:
                        img.analyze_all_wings()
            if hasattr(self, "interpretation_widget") and hasattr(self.interpretation_widget, "refresh_breed_combo"):
                self.interpretation_widget.refresh_breed_combo()
                self.target_breed = self.interpretation_widget.target_breed
                self.analysis_widget.target_breed = self.target_breed
            self.graphs_widget.refresh_breed_combo()
            self._update_wings_table()
            self._update_display()
            self._update_analysis_widget()
            self._update_batch_widget()
            self._update_interpretation_widgets()
            self.statusBar().showMessage("✅ Эталоны пород обновлены - все пробы пересчитаны", 4500)

    def _on_breed_score_mode_changed(self, mode: str):
        norm = normalize_breed_score_mode(mode)
        self.breed_score_mode = norm
        self._save_breed_score_mode()
        if hasattr(self, "analysis_widget"):
            self.analysis_widget.set_breed_score_mode(norm, refresh=False)
        if hasattr(self, "interpretation_widget"):
            self.interpretation_widget.set_breed_score_mode(norm)
        if hasattr(self, "global_interpretation_widget"):
            self.global_interpretation_widget.set_breed_score_mode(norm)
        if hasattr(self, "batch_widget"):
            self.batch_widget.set_breed_score_mode(norm)
        self._update_analysis_widget()
        self._update_batch_widget()
        self._update_interpretation_widgets()
        label = (
            "Исправленный порог (5 б. от 90%)"
            if norm == BREED_SCORE_MODE_THRESHOLD_90
            else "По «Порода по крыльям» v.2.5 (5 б. только за 100%)"
        )
        self.statusBar().showMessage(f"Шкала п.6 переключена: {label}", 4000)

    def _on_target_breed_changed(self, breed_key: str):
        self.target_breed = breed_key or "auto"
        self.analysis_widget.target_breed = self.target_breed
        self._update_analysis_widget()
        self._update_batch_widget()
        self._update_global_interpretation()

    def _on_caste_changed(self, caste: str):
        if caste == "drone" and not self._check_feature("drone_mode"):
            self.analysis_widget.set_caste(self.caste, refresh=False)
            return
        self.caste = "drone" if caste == "drone" else "worker"
        self.analysis_widget.set_caste(self.caste)
        self._refresh_analysis_modes()

    def _on_science_mode_changed(self, enabled: bool):
        if enabled and not self._check_feature("mahalanobis_cva"):
            self.analysis_widget.set_science_mode(self.science_mode, refresh=False)
            return
        self.science_mode = bool(enabled)
        self.analysis_widget.set_science_mode(self.science_mode)
        self._refresh_analysis_modes()

    def _refresh_analysis_modes(self):
        if self.current_image is not None and not self.single_wing_mode:
            self.current_image.caste = self.caste
            self.current_image.science_mode = self.science_mode
        self._save_calc_prefs()
        self._update_analysis_widget()
        self._update_batch_widget()
        self._update_interpretation_widgets()

    def _on_mating_mode_changed(self, mode: str):
        """Синхронизация режима Чистопородная / Свободноспаренная между вкладками."""
        norm = "free_mated" if str(mode or "") == "free_mated" else "purebred"
        self.mating_mode = norm
        self._save_calc_prefs()
        if hasattr(self, "analysis_widget"):
            self.analysis_widget.mating_mode = norm
        self._update_analysis_widget()
        self._update_batch_widget()
        self._update_global_interpretation(force=True)

    def _apply_light_theme(self):
        """Применить современную лёгкую светлую тему (чистый QSS, 0 лишней ОЗУ, адаптация под любое разрешение)."""
        app_inst = QApplication.instance()
        if app_inst is not None:
            app_inst.setStyle("Fusion")
        base_px = getattr(self, "_ui_font_px", 13)
        if sys.platform == "win32":
            font_family_rule = 'font-family: "Segoe UI", Arial;'
        elif sys.platform == "darwin":
            font_family_rule = 'font-family: "Helvetica Neue", Arial;'
        else:
            font_family_rule = 'font-family: "DejaVu Sans", Arial;'
        style = """
            QMainWindow, QWidget {
                background-color: #f4f6fa;
                color: #1e293b;
                __FONT_FAMILY__
                font-size: __BASE_PX__px;
            }
            QGroupBox {
                background-color: #ffffff;
                border: 1px solid #dbe3ee;
                border-radius: 8px;
                margin-top: 12px;
                padding: 10px 10px 8px 10px;
                font-weight: 600;
                color: #1e3a8a;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 6px;
                background-color: #ffffff;
                border-radius: 4px;
            }
            QTableWidget, QTableView {
                background-color: #ffffff;
                alternate-background-color: #f8fafc;
                gridline-color: #e2e8f0;
                border: 1px solid #dbe3ee;
                border-radius: 6px;
                selection-background-color: #dbeafe;
                selection-color: #0f172a;
            }
            QTableWidget::item {
                padding: 5px 6px;
            }
            QTableWidget::item:selected {
                background-color: #dbeafe;
                color: #0f172a;
            }
            QHeaderView::section {
                background-color: #f1f5f9;
                color: #334155;
                padding: 6px 8px;
                border: none;
                border-right: 1px solid #e2e8f0;
                border-bottom: 1px solid #cbd5e1;
                font-weight: 600;
            }
            QPushButton, QToolButton {
                background-color: #ffffff;
                border: 1px solid #cbd5e1;
                border-radius: 6px;
                padding: 5px 11px;
                color: #1e293b;
            }
            QPushButton:hover, QToolButton:hover {
                background-color: #eff6ff;
                border-color: #60a5fa;
                color: #1d4ed8;
            }
            QPushButton:pressed, QToolButton:pressed {
                background-color: #dbeafe;
                border-color: #2563eb;
            }
            QPushButton:checked, QToolButton:checked {
                background-color: #dbeafe;
                border-color: #2563eb;
                color: #1d4ed8;
                font-weight: 600;
            }
            QPushButton:disabled, QToolButton:disabled {
                background-color: #f8fafc;
                color: #94a3b8;
                border-color: #e2e8f0;
            }
            QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
                background-color: #ffffff;
                color: #1e293b;
                border: 1px solid #cbd5e1;
                border-radius: 6px;
                padding: 4px 8px;
                min-height: 22px;
            }
            QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {
                border-color: #94a3b8;
            }
            QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
                border: 1.5px solid #2563eb;
                background-color: #ffffff;
            }
            QComboBox {
                padding-right: 24px;
            }
            QComboBox QAbstractItemView {
                background-color: #ffffff;
                color: #1e293b;
                border: 1px solid #cbd5e1;
                border-radius: 6px;
                selection-background-color: #eff6ff;
                selection-color: #1d4ed8;
                padding: 3px;
            }
            QListWidget {
                background-color: #ffffff;
                border: 1px solid #dbe3ee;
                border-radius: 6px;
                padding: 2px;
            }
            QListWidget::item {
                padding: 5px 7px;
                border-radius: 4px;
            }
            QListWidget::item:hover {
                background-color: #f1f5f9;
            }
            QListWidget::item:selected {
                background-color: #dbeafe;
                color: #0f172a;
                font-weight: 600;
            }
            QLabel {
                color: #1e293b;
                background-color: transparent;
            }
            QCheckBox, QRadioButton {
                color: #1e293b;
                spacing: 6px;
                background-color: transparent;
            }
            QTabWidget::pane {
                border: 1px solid #dbe3ee;
                border-radius: 6px;
                background-color: #ffffff;
                top: -1px;
            }
            QTabBar::tab {
                background-color: #eef2f7;
                color: #475569;
                border: 1px solid #dbe3ee;
                border-bottom: none;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
                padding: 7px 7px;
                margin-right: 3px;
                font-weight: 600;
            }
            QTabBar::tab:selected {
                background-color: #ffffff;
                color: #1d4ed8;
                border-top: 3px solid #2563eb;
                padding-top: 5px;
            }
            QTabBar::tab:hover:!selected {
                background-color: #e2e8f0;
                color: #1e293b;
            }
            QMenuBar {
                background-color: #ffffff;
                color: #1e293b;
                border-bottom: 1px solid #e2e8f0;
                padding: 2px 4px;
            }
            QMenuBar::item {
                padding: 4px 9px;
                border-radius: 4px;
            }
            QMenuBar::item:selected {
                background-color: #eff6ff;
                color: #1d4ed8;
            }
            QMenu {
                background-color: #ffffff;
                color: #1e293b;
                border: 1px solid #cbd5e1;
                border-radius: 6px;
                padding: 4px;
            }
            QMenu::item {
                padding: 6px 18px 6px 12px;
                border-radius: 4px;
            }
            QMenu::item:selected {
                background-color: #eff6ff;
                color: #1d4ed8;
            }
            QMenu::separator {
                height: 1px;
                background: #e2e8f0;
                margin: 4px 6px;
            }
            QToolBar {
                background-color: #ffffff;
                border: none;
                border-bottom: 1px solid #e2e8f0;
                spacing: 4px;
                padding: 4px 6px;
            }
            QToolBar QToolButton {
                padding: 5px 9px;
                border-radius: 6px;
            }
            QStatusBar {
                background-color: #ffffff;
                color: #475569;
                border-top: 1px solid #e2e8f0;
            }
            QSplitter::handle {
                background-color: #e2e8f0;
            }
            QSplitter::handle:hover {
                background-color: #93c5fd;
            }
            QProgressBar {
                border: 1px solid #cbd5e1;
                border-radius: 6px;
                text-align: center;
                background-color: #f1f5f9;
                color: #1e293b;
                font-weight: 600;
            }
            QProgressBar::chunk {
                background-color: #2563eb;
                border-radius: 5px;
            }
            QScrollBar:vertical {
                background: transparent;
                width: 9px;
                margin: 2px;
            }
            QScrollBar::handle:vertical {
                background: #cbd5e1;
                border-radius: 4px;
                min-height: 24px;
            }
            QScrollBar::handle:vertical:hover {
                background: #94a3b8;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
            }
            QScrollBar:horizontal {
                background: transparent;
                height: 9px;
                margin: 2px;
            }
            QScrollBar::handle:horizontal {
                background: #cbd5e1;
                border-radius: 4px;
                min-width: 24px;
            }
            QScrollBar::handle:horizontal:hover {
                background: #94a3b8;
            }
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
                width: 0px;
            }
            QToolTip {
                background-color: #1e293b;
                color: #f8fafc;
                border: 1px solid #334155;
                border-radius: 5px;
                padding: 5px 8px;
            }
        """.replace("__BASE_PX__", str(base_px)).replace("__FONT_FAMILY__", font_family_rule)
        self.setStyleSheet(style)

    def _load_models(self):
        """Загрузка моделей"""
        if not TORCH_AVAILABLE:
            self.statusBar().showMessage(
                "🟠 Модуль нейросетевого распознавания не загружен. Доступна работа с готовыми TPS и ручная разметка."
            )
            return

        try:
            from ultralytics import YOLO

            app_dir = Path(__file__).resolve().parent.parent
            project_root = app_dir.parent

            base_dirs = []
            runtime_dir = getattr(sys, "_MEIPASS", "")
            if runtime_dir:
                base_dirs.append(Path(runtime_dir))
            if getattr(sys, "frozen", False):
                exe_dir = Path(sys.executable).resolve().parent
                base_dirs.extend([exe_dir, exe_dir / "_internal"])
            base_dirs.extend([project_root, app_dir])

            search_dirs = []
            seen_dirs = set()
            for base_dir in base_dirs:
                for candidate in (base_dir / "models", base_dir, base_dir / "neurowings"):
                    candidate_key = str(candidate).lower()
                    if candidate_key in seen_dirs:
                        continue
                    seen_dirs.add(candidate_key)
                    search_dirs.append(candidate)

            for name in ["yolo_detect_best.pt", "detect_best.pt"]:
                for search_dir in search_dirs:
                    path = search_dir / name
                    if path.exists():
                        from ..core.models import verify_model
                        verify_model(path)
                        self.model_det = YOLO(str(path))
                        break
                if self.model_det:
                    break

            for name in ["yolo_pose_best.pt", "pose_best.pt", "best.pt"]:
                for search_dir in search_dirs:
                    path = search_dir / name
                    if path.exists():
                        from ..core.models import verify_model
                        verify_model(path)
                        self.model_pose = YOLO(str(path))
                        break
                if self.model_pose:
                    break

            for search_dir in search_dirs:
                s2_path = search_dir / "stage2_best.pth"
                if s2_path.exists() and self.model_stage2 is None:
                    self.model_stage2 = load_stage2_model(s2_path, self.device)
                sp_path = search_dir / "subpixel_best.pth"
                if sp_path.exists() and self.model_subpixel is None:
                    self.model_subpixel = load_subpixel_model(sp_path, self.device)
                port_path = search_dir / "stage2_portable.pth"
                if port_path.exists() and self.model_stage2_portable is None:
                    self.model_stage2_portable = load_stage2_portable_model(port_path, self.device)

            if self.model_det and self.model_pose:
                self.statusBar().showMessage(
                    "✅ Программа готова к работе. Откройте скан крыльев и нажмите «⚡ Обработать»"
                )
            else:
                self.statusBar().showMessage(
                    "✅ Программа готова к работе (режим TPS / ручной разметки). Откройте скан или папку."
                )

        except ImportError:
            self.statusBar().showMessage(
                "✅ Программа готова к работе. Откройте скан крыльев или файл TPS."
            )
        except Exception as e:
            print(f"Ошибка загрузки моделей: {e}")
            self.statusBar().showMessage(
                "✅ Программа готова к работе. Откройте скан крыльев."
            )

    def _show_point_settings(self):
        """Показать настройки точек"""
        dialog = PointSettingsDialog(self.point_radius, self.point_color, self)
        if dialog.exec_():
            new_radius, new_color = dialog.get_settings()
            if new_color != self.point_color:
                self._custom_point_color_set = True
            self.point_radius = new_radius
            self.point_color = new_color
            self._update_display()

    @staticmethod
    def _find_tps_for_image(img_path: Path) -> Optional[Path]:
        """Найти парный .tps/.TPS файл без учёта регистра расширения."""
        tps = neighboring_tps_path(img_path)
        return tps if tps.is_file() and not tps_reserved_by_sibling(img_path, tps) else None

    def _save_reviewed_points(self):
        from .correction_dialog import save_reviewed_points

        save_reviewed_points(self)

    def _compare_family_samples(self):
        from .family_samples import compare_family_samples

        compare_family_samples(self)

    def _compare_automatic_points(self):
        from .point_review import PointReviewDialog, compare_points

        paths = self._get_checked_file_paths() or list(self.images)
        rows, missing = compare_points(self.images, paths)
        if not rows:
            QMessageBox.information(
                self, "Сравнить с авторазметкой",
                "Нужен проект с сохранёнными автоматическими точками. "
                "Выберите снимки с разметкой NeuroWings. В одном файле TPS хранится только итог.",
            )
            return
        dialog = PointReviewDialog(rows, missing, self)
        try:
            if dialog.exec_() and dialog.table.currentRow() >= 0:
                path, index = rows[dialog.table.currentRow()][:2]
                self._goto_source_wing(path, index)
        finally:
            dialog.deleteLater()

    def _open_files(self):
        """Открыть один или несколько файлов сканов/фото"""
        exts = " ".join(f"*{e} *{e.upper()}" for e in ALLOWED_IMAGE_EXTENSIONS)
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Выберите скан или фото крыльев",
            str(self._get_dialog_dir()),
            f"Изображения крыльев ({exts});;Все файлы (*.*)",
            options=QFileDialog.DontUseNativeDialog,
        )
        if files:
            paths = [Path(f) for f in files if Path(f).exists()]
            if paths:
                self._remember_dialog_dir(paths[0].parent)
                self._load_file_paths(paths)

    def _open_folder(self):
        """Открыть папку с изображениями"""
        folder = QFileDialog.getExistingDirectory(
            self,
            "Выбрать папку со сканами крыльев",
            str(self._get_dialog_dir()),
            options=QFileDialog.ShowDirsOnly | QFileDialog.DontUseNativeDialog,
        )
        if folder:
            self._remember_dialog_dir(Path(folder))
            self._load_folder()

    def _load_folder(self):
        """Загрузить файлы из папки (все форматы без учёта регистра)"""
        if getattr(self, "_closing", False):
            return
        if not self.current_folder:
            return
        images = [
            p for p in self.current_folder.iterdir()
            if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS
        ]
        # Графики и сводки по-прежнему можно выбрать явно через «Открыть».
        chosen = []
        for path in images:
            name = path.name.casefold()
            summary = name == "сводка_пасеки.png" or name.endswith("_сводка.png")
            chart = name == "графики.png" or name.endswith("_графики.png")
            if not (summary or chart) or self._find_tps_for_image(path) is not None:
                chosen.append(path)
        if images and not chosen:
            self.statusBar().showMessage("В папке только графики и сводки. Их можно выбрать через «Открыть».")
            return
        self._load_file_paths(sorted(chosen, key=lambda p: p.name.casefold()))
        if len(chosen) < len(images) and any(str(p) in self.images for p in chosen):
            self.statusBar().showMessage(
                self.statusBar().currentMessage() +
                f" Пропущено графиков и сводок: {len(images) - len(chosen)}. Их можно выбрать через «Открыть».", 15000,
            )

    def _load_file_paths(self, image_paths: List[Path]):
        """Загрузить список путей к изображениям"""
        if self._recognition_busy():
            self.statusBar().showMessage("Дождитесь завершения распознавания перед загрузкой новых файлов")
            return
        if getattr(self, "split_worker", None) and self.split_worker.isRunning():
            self.statusBar().showMessage("Дождитесь завершения нарезки скана (Ножницы) перед загрузкой новых файлов")
            return
        if not self._confirm_close():
            return
        self._cancel_adding()
        self._clear_split_regions(update_ui=False)
        self.current_image = None
        self.selected_wing_idx = -1
        self._current_display_is_proxy = False
        if hasattr(self, "view") and hasattr(self.view, "cancel_drawing"):
            self.view.cancel_drawing()
        self.pixmap_items.clear()
        self.pixmap_item = None
        self.point_items.clear()
        self.wing_labels.clear()
        self.bbox_items.clear()
        self.measurement_lines.clear()
        self.split_region_items.clear()
        self.temp_add_items.clear()
        self.scene.clear()
        self._undo_stack.clear()
        self._redo_stack.clear()
        self.images.clear()
        clear_image_cache()

        seen = set()
        unique_paths = []
        for p in image_paths:
            key = str(p.resolve()) if p.exists() else str(p)
            if key not in seen:
                seen.add(key)
                unique_paths.append(p)

        warnings = []
        accepted = []
        self.file_list.blockSignals(True)
        try:
            self.file_list.clear()
            for img_path in unique_paths:
                try:
                    width, height = validate_image(img_path)
                except ValueError:
                    warnings.append(f"Скан «{img_path.name}» пуст или имеет неверный формат.")
                    continue
                except OSError:
                    warnings.append(f"Скан «{img_path.name}» повреждён или не читается.")
                    continue
                accepted.append(img_path)
                idx = len(accepted)
                img_data = ImageData(path=img_path, width=width, height=height, dpi=read_image_dpi(img_path))
                self.images[str(img_path)] = img_data

                self._load_tps_for_image(img_data, self._find_tps_for_image(img_path))
                if img_data.tps_load_warning:
                    warnings.append(img_data.tps_load_warning)

                has_data = "✓" if img_data.wings else "○"
                item = QListWidgetItem(f"{has_data} {idx}) {img_path.name}")
                item.setData(Qt.UserRole, str(img_path))
                item.setToolTip(img_path.name)
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Unchecked)
                self.file_list.addItem(item)

            if self.file_list.count() > 0:
                self.file_list.setCurrentRow(0)
        finally:
            self.file_list.blockSignals(False)

        self._last_checked_paths = tuple(self._get_checked_file_paths())
        self._merged_colony_custom_name = ""
        self._merged_colony_sources_key = ()
        self._refresh_file_list_labels()
        self._update_batch_widget()

        unique_paths = accepted
        if self.file_list.count() > 0:
            self._load_current_image()
            unique_paths = [p for p in unique_paths if str(p) in self.images]
            n_total = len(unique_paths)
            n_with_tps = sum(1 for p in unique_paths if self.images[str(p)].wings)
            n_new = n_total - n_with_tps
            if hasattr(self, "statusBar"):
                try:
                    if n_total == 1:
                        if n_with_tps == 1:
                            self.statusBar().showMessage(
                                "📂 Открыт 1 файл: подгружена готовая разметка .tps (оригинал на диске не изменяется). "
                                "Для свежего распознавания нажмите «🔄 Распознать с нуля».",
                                8000,
                            )
                        else:
                            self.statusBar().showMessage(
                                "📂 Открыт 1 файл (распознавание ещё не запускалось). Нажмите «⚡ Обработать» (или Пробел).",
                                7000,
                            )
                    elif n_with_tps == 0:
                        self.statusBar().showMessage(
                            f"📂 Открыта папка ({n_total} файлов). Показан 1-й скан - распознавание ещё не запускалось. "
                            "Нажмите «⚡ Обработать» (для всей папки сначала нажмите «✓» над списком файлов слева).",
                            9000,
                        )
                    else:
                        self.statusBar().showMessage(
                            f"📂 Открыта папка ({n_total} файлов: с готовым .tps - {n_with_tps}, новых - {n_new}). "
                            "Исходные .tps не изменяются при открытии; для обработки нажмите «⚡ Обработать».",
                            9000,
                        )
                except Exception:
                    pass
            # На компьютерах с большим объёмом ОЗУ фоново прогреваем кэш сканов папки
            if (
                len(unique_paths) > 1
                and getattr(self.compute_profile, "preload_folder_in_ram", False)
                and os.environ.get("QT_QPA_PLATFORM") != "offscreen"
            ):
                import threading
                preload_targets = unique_paths[1 : max(2, self.compute_profile.pixmap_cache_size)]
                threading.Thread(
                    target=preload_rgb_parallel,
                    args=(preload_targets, self.compute_profile.io_workers),
                    daemon=True,
                ).start()
        else:
            self._reset_to_empty_state()
        if warnings:
            self.statusBar().showMessage(" ".join(warnings), 15000)

    @staticmethod
    def _tps_file_needs_excel_repair(tps_path: Path) -> bool:
        """Проверить, содержит ли .tps координаты в формате, отличном от целых с запятой."""
        try:
            if not tps_path or not tps_path.exists():
                return False
            raw = tps_path.read_bytes()
            try:
                text = raw.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = raw.decode("cp1251", errors="ignore")
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            i = 0
            while i < len(lines):
                upper = lines[i].upper()
                if upper.startswith("LM="):
                    try:
                        cnt = int(lines[i].split("=", 1)[1])
                    except ValueError:
                        return True
                    for k in range(1, cnt + 1):
                        if i + k >= len(lines):
                            return True
                        parts = lines[i + k].split()
                        if len(parts) != 2:
                            return True
                        for token in parts:
                            if "." in token:
                                return True
                            if "," in token:
                                frac = token.split(",", 1)[1]
                                if any(ch != "0" for ch in frac):
                                    return True
                    i += cnt + 1
                    continue
                i += 1
            return False
        except Exception:
            return False

    def _load_tps_for_image(self, img_data: ImageData, tps_path: Optional[Path]):
        """Прочитать TPS и проверить, к какой разметке относится файл проекта."""
        try:
            remember_scan_version(img_data)
        except OSError:
            img_data.tps_load_warning = f"Скан «{img_data.path.name}» недоступен. Откройте его заново."
            img_data.ignore_external_tps = True
            return
        tps = tps_path or neighboring_tps_path(img_data.path)
        img_data.measurement_source = None
        img_data.is_external_tps = tps_path is not None
        img_data.ignore_external_tps = False
        img_data.tps_load_warning = ""
        if tps_path is not None:
            try:
                img_data.external_tps_fingerprint = tps_fingerprint(tps)
                load_tps_into_image(img_data, tps)
            except (OSError, ValueError) as exc:
                img_data.tps_load_warning = f"Разметка «{tps.name}» не читается. Скан открыт без точек. {exc}"
                return

        try:
            if load_project(img_data, tps, fingerprint=img_data.external_tps_fingerprint):
                img_data.is_external_tps = False
            elif img_data.tps_load_warning:
                # Точки из самого TPS тоже относятся к прежнему снимку.
                empty = ImageData(
                    path=img_data.path, width=img_data.width, height=img_data.height, dpi=img_data.dpi,
                    is_external_tps=tps_path is not None, ignore_external_tps=True,
                    tps_load_warning=img_data.tps_load_warning,
                )
                vars(img_data).update(vars(empty))
                return
        except (OSError, ValueError, TypeError, KeyError):
            # TPS уже прочитан. Повреждённый файл проекта не даёт права писать в TPS.
            pass
        img_data.is_processed = tps_path is not None or bool(img_data.wings)
        img_data.analyze_all_wings()

    def _update_tps_source_banner(self):
        """Показать или скрыть баннер защиты внешнего .tps (TPSDig2 / ручная разметка)."""
        if not hasattr(self, "tps_source_banner"):
            return
        img = self.current_image
        if not img or not img.path or _coordinates_only(img.path):
            self.tps_source_banner.setVisible(False)
            return
        tps_existing = self._find_tps_for_image(img.path)
        if tps_existing is None:
            self.tps_source_banner.setVisible(False)
            return

        if img.tps_load_warning and not img.wings:
            self.tps_source_banner.setStyleSheet("#tpsSourceBanner { background-color: #fff9db; }")
            self.lbl_tps_source_banner.setStyleSheet("color: #664d03; background: transparent;")
            self.lbl_tps_source_banner.setText(img.tps_load_warning)
            self.btn_reprocess_fresh.setVisible(True)
            self.btn_reload_tps.setVisible(False)
            self.tps_source_banner.setVisible(True)
        elif getattr(img, "ignore_external_tps", False):
            self.tps_source_banner.setStyleSheet(
                "#tpsSourceBanner { background-color: #e7f5ff; border-bottom: 1px solid #74c0fc; }"
                "#tpsSourceBanner QPushButton { padding: 3px 9px; font-weight: 600; }"
            )
            self.lbl_tps_source_banner.setStyleSheet("color: #1864ab; background: transparent;")
            note = "Новые точки пока только в окне. Для записи нажмите «Сохранить». " if img.is_modified else ""
            self.lbl_tps_source_banner.setText(
                f"{note}Фото и исходный файл «{tps_existing.name}» не изменены."
            )
            self.btn_reprocess_fresh.setVisible(True)
            self.btn_reload_tps.setVisible(True)
            self.tps_source_banner.setVisible(True)
        elif getattr(img, "is_external_tps", False):
            self.tps_source_banner.setStyleSheet(
                "#tpsSourceBanner { background-color: #fff9db; border-bottom: 1px solid #ffd43b; }"
                "#tpsSourceBanner QPushButton { padding: 3px 9px; font-weight: 600; }"
            )
            self.lbl_tps_source_banner.setStyleSheet("color: #664d03; background: transparent;")
            sep_note = "формат TPSDig2" if getattr(img, "tps_decimal_sep", ",") == "." else "ручная/внешняя разметка"
            self.lbl_tps_source_banner.setText(
                f"📌 Загружена разметка из «{tps_existing.name}» ({len(img.wings)} кр., {sep_note}). "
                "Исходный .tps защищён от перезаписи."
            )
            self.btn_reprocess_fresh.setVisible(True)
            self.btn_reload_tps.setVisible(False)
            self.tps_source_banner.setVisible(True)
        else:
            self.tps_source_banner.setVisible(False)

    def _confirm_replacing_edits(self, image: ImageData, action: str, *, interactive=True,
                                 changed_during_run=False) -> bool:
        if not image.is_modified and not changed_during_run:
            return True
        if not interactive:
            return False
        reason = "Разметка изменилась во время распознавания" if changed_during_run else "Есть несохранённая разметка"
        detail = "Фото не изменится. Точки хранятся отдельно в файле .tps."
        if image.is_external_tps or image.ignore_external_tps:
            detail = "Заменятся только точки в окне. Фото и исходный файл .tps не изменятся."
        return QMessageBox.question(
            self, action,
            f"«{image.path.name}». {reason}. Заменить её новой разметкой?\n\n{detail}",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        ) == QMessageBox.Yes

    def _reprocess_from_scratch(self):
        """До получения новых точек сохранять текущую разметку и историю правок."""
        if not self.current_image or not self.current_image.path:
            self.statusBar().showMessage("Сначала откройте скан крыльев")
            return
        if _coordinates_only(self.current_image.path):
            self.statusBar().showMessage("Для распознавания нужен скан крыльев")
            return
        self._process_images([self.current_image.path], force=True)

    def _reload_from_tps(self):
        """Снова загрузить исходные точки из файла .tps рядом с текущим сканом."""
        if not self.current_image or not self.current_image.path:
            return
        tps_path = self._find_tps_for_image(self.current_image.path)
        if tps_path is None:
            self.statusBar().showMessage("Рядом со сканом файл .tps не найден")
            return
        image = self.current_image
        if not self._check_scan_version(image):
            return
        restored = copy.deepcopy(image)
        self._load_tps_for_image(restored, tps_path)
        if restored.tps_load_warning:
            self.statusBar().showMessage(restored.tps_load_warning, 15000)
            return
        if not self._confirm_replacing_edits(image, "Вернуть разметку из TPS"):
            return
        restored.is_modified = False
        restored._unsaved_auto_state = None
        restored.source_format = "tps"
        restored._aek_imported = False
        vars(image).update(vars(restored))
        self._discard_edit_history({str(image.path)})
        self._refresh_file_list_labels()
        self._update_tps_source_banner()
        self._update_display()
        self._update_analysis_widget()
        self._update_interpretation_widgets()
        self._update_batch_widget()
        self.statusBar().showMessage(
            f"📂 Загружены исходные точки из «{tps_path.name}» ({len(self.current_image.wings)} кр.)",
            5000,
        )

    def _on_file_clicked(self, item):
        """Обработка клика по файлу без повторной загрузки уже открытого файла."""
        if not item:
            return
        path = item.data(Qt.UserRole)
        if self.current_image is not None and path and str(self.current_image.path) == str(path):
            return
        self._load_current_image()

    def _on_file_row_changed(self, row: int):
        """Переключение текущего файла стрелками вверх/вниз или кликом без двойной загрузки."""
        if row < 0 or row >= self.file_list.count():
            return
        item = self.file_list.item(row)
        if not item:
            return
        path = item.data(Qt.UserRole)
        if not path or path not in self.images:
            return
        if self.current_image is not None and str(self.current_image.path) == str(path):
            return
        self._load_current_image()

    def _get_checked_file_paths(self) -> List[str]:
        """Вернуть пути файлов, отмеченных галочкой в левой панели."""
        checked = []
        for i in range(self.file_list.count()):
            it = self.file_list.item(i)
            if it is not None and it.checkState() == Qt.Checked:
                p = it.data(Qt.UserRole)
                if p:
                    checked.append(str(p))
        return checked

    def _show_file_list_context_menu(self, pos):
        """Контекстное меню ПКМ на списке файлов слева."""
        item = self.file_list.itemAt(pos)
        checked_paths = self._get_checked_file_paths()
        if item is None and self.file_list.count() == 0:
            return

        menu = QMenu(self)
        clicked_path = str(item.data(Qt.UserRole)) if item is not None and item.data(Qt.UserRole) else None

        if clicked_path:
            act_remove_one = menu.addAction("❌ Убрать файл из списка")
            act_remove_one.triggered.connect(
                lambda: self._remove_files_from_list([clicked_path], confirm=False)
            )

        if checked_paths:
            act_remove_checked = menu.addAction(f"❌ Убрать отмеченные файлы ({len(checked_paths)})")
            act_remove_checked.triggered.connect(
                lambda: self._remove_files_from_list(checked_paths, confirm=True)
            )

        if self.file_list.count() > 0:
            act_clear_all = menu.addAction("🧹 Очистить весь список файлов")
            act_clear_all.triggered.connect(self._clear_file_list)

        total_files = self.file_list.count()
        if len(checked_paths) >= 2 or total_files >= 2:
            menu.addSeparator()
            use_checked = len(checked_paths) >= 2
            if use_checked:
                merge_label = f"🔗 Объединить отмеченные файлы в 1 семью ({len(checked_paths)} шт.)"
            else:
                merge_label = f"🔗 Объединить все файлы в 1 семью ({total_files} шт.)"
            act_merge = menu.addAction(merge_label)

            def _merge_and_open_analysis():
                if not use_checked and checked_paths:
                    self._deselect_all_files()
                if not self.chk_single_wing.isChecked():
                    self.chk_single_wing.setChecked(True)
                else:
                    self._toggle_single_wing_mode(True)
                analysis_idx = self.tab_widget.indexOf(self.analysis_widget)
                if analysis_idx >= 0:
                    self.tab_widget.setCurrentIndex(analysis_idx)

            act_merge.triggered.connect(_merge_and_open_analysis)

        if clicked_path:
            menu.addSeparator()
            act_split = menu.addAction("✂ Разбить скан на семьи (Ножницы)")

            def _open_and_split():
                row = self.file_list.row(item)
                if row >= 0:
                    self.file_list.blockSignals(True)
                    try:
                        self.file_list.setCurrentRow(row)
                    finally:
                        self.file_list.blockSignals(False)
                    if self.current_image is None or str(self.current_image.path) != clicked_path:
                        self._load_current_image()
                self.tab_widget.setCurrentIndex(0)
                self._set_edit_mode(EditMode.SPLIT)

            act_split.triggered.connect(_open_and_split)

        menu.exec_(self.file_list.mapToGlobal(pos))

    def _refresh_file_list_labels(self):
        """Обновить нумерацию и маркеры готовности всех строк списка файлов."""
        self.file_list.blockSignals(True)
        try:
            for idx in range(self.file_list.count()):
                item = self.file_list.item(idx)
                if item is None:
                    continue
                path_str = item.data(Qt.UserRole)
                img_data = self.images.get(path_str)
                if img_data is not None:
                    mark = "✓" if img_data.wings else "○"
                    tip = img_data.path.name
                    method = next((w.recovery_method for w in img_data.wings
                                   if getattr(w, "recovery_method", "")), "")
                    if method:
                        mark = "↻"
                        how = "отражённой копии" if method == "mirror" else "копии с полями"
                        tip += f"\nПовторный поиск на {how}. Проверьте точки 1 и 4."
                    item.setText(f"{mark} {idx + 1}) {img_data.path.name}")
                    item.setToolTip(tip)
        finally:
            self.file_list.blockSignals(False)
        self._update_files_stats()

    def _remove_files_action(self):
        """Убрать отмеченные галочкой файлы или текущий файл из списка работы."""
        checked_paths = self._get_checked_file_paths()
        if checked_paths:
            self._remove_files_from_list(checked_paths, confirm=True)
        elif self.current_image is not None:
            self._remove_current_file()
        else:
            self.statusBar().showMessage("Список файлов пуст")

    def _remove_current_file(self):
        """Убрать текущий файл из списка работы (исходный файл на диске сохраняется)."""
        if self.current_image is None:
            self.statusBar().showMessage("Нет выбранного файла для удаления из списка")
            return
        self._remove_files_from_list([str(self.current_image.path)], confirm=False)

    def _clear_file_list(self):
        """Очистить весь список файлов из рабочей области (файлы на диске не удаляются)."""
        n = self.file_list.count()
        if n == 0:
            return
        reply = QMessageBox.question(
            self,
            "Очистить список файлов",
            f"Очистить весь список файлов ({n} шт.)?\nФайлы на диске останутся нетронутыми.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return
        all_paths = [
            str(self.file_list.item(i).data(Qt.UserRole))
            for i in range(n)
            if self.file_list.item(i) is not None and self.file_list.item(i).data(Qt.UserRole)
        ]
        self._remove_files_from_list(all_paths, confirm=False)

    def _remove_files_from_list(self, paths_to_remove: List[str], confirm: bool = True) -> int:
        """Убрать указанные файлы из левого списка и оперативной памяти (без удаления с диска)."""
        if self._recognition_busy():
            self.statusBar().showMessage("Дождитесь завершения распознавания перед удалением файлов из списка")
            return 0
        if getattr(self, "split_worker", None) and self.split_worker.isRunning():
            self.statusBar().showMessage("Дождитесь завершения нарезки скана перед удалением файлов из списка")
            return 0

        targets: List[str] = []
        seen = set()
        for p in paths_to_remove:
            ps = str(p)
            if ps in self.images and ps not in seen:
                seen.add(ps)
                targets.append(ps)
        if not targets:
            return 0

        if confirm:
            reply = QMessageBox.question(
                self,
                "Убрать файлы из списка",
                f"Убрать выбранные файлы ({len(targets)} шт.) из списка?\nИсходные файлы на диске не удаляются.",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes,
            )
            if reply != QMessageBox.Yes:
                return 0

        modified_targets = [self.images[p] for p in targets if self.images[p].is_modified]
        if modified_targets:
            reply = QMessageBox.question(
                self,
                "Сохранить?",
                f"Есть {len(modified_targets)} несохранённых файлов среди убираемых. Сохранить перед удалением из списка?",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
            )
            if reply == QMessageBox.Cancel:
                return 0
            if reply == QMessageBox.Save:
                for img_data in modified_targets:
                    if not self._save_tps(img_data):
                        return 0

        old_current_row = self.file_list.currentRow()
        target_set = set(targets)
        removing_current = (
            self.current_image is not None and str(self.current_image.path) in target_set
        )

        self.file_list.blockSignals(True)
        try:
            for row in range(self.file_list.count() - 1, -1, -1):
                it = self.file_list.item(row)
                if it is not None and str(it.data(Qt.UserRole)) in target_set:
                    self.file_list.takeItem(row)
        finally:
            self.file_list.blockSignals(False)

        for p in targets:
            self.images.pop(p, None)
            try:
                evict_image_cache(p)
            except Exception:
                pass

        self._discard_edit_history(target_set)

        self._refresh_file_list_labels()

        if self.file_list.count() == 0:
            self._reset_to_empty_state()
        elif removing_current:
            self.current_image = None
            next_row = min(max(0, old_current_row), self.file_list.count() - 1)
            self.file_list.blockSignals(True)
            try:
                self.file_list.setCurrentRow(next_row)
            finally:
                self.file_list.blockSignals(False)
            self._load_current_image()
        elif self.current_image is not None:
            cur_p = str(self.current_image.path)
            self.file_list.blockSignals(True)
            try:
                for row in range(self.file_list.count()):
                    it = self.file_list.item(row)
                    if it is not None and str(it.data(Qt.UserRole)) == cur_p:
                        self.file_list.setCurrentRow(row)
                        break
            finally:
                self.file_list.blockSignals(False)

        self._last_checked_paths = tuple(self._get_checked_file_paths())
        self._merged_colony_custom_name = ""
        self._update_batch_widget()
        self._update_interpretation_widgets()
        if self.single_wing_mode:
            self._update_analysis_widget()

        self.statusBar().showMessage(
            f"Убрано из списка: {len(targets)} файл(ов). Исходные файлы на диске сохранены."
        )
        return len(targets)

    def _reset_to_empty_state(self):
        """Полностью сбросить рабочую область в пустое состояние после очистки списка файлов."""
        self._cancel_adding()
        self._clear_split_regions(update_ui=False)
        if hasattr(self, "view") and hasattr(self.view, "cancel_drawing"):
            self.view.cancel_drawing()
        self.current_image = None
        self.selected_wing_idx = -1
        self._current_display_is_proxy = False
        self._last_checked_paths = ()
        self._merged_colony_custom_name = ""
        self._merged_colony_sources_key = ()
        self.pixmap_items.clear()
        self.pixmap_item = None
        self.point_items.clear()
        self.wing_labels.clear()
        self.bbox_items.clear()
        self.measurement_lines.clear()
        self.split_region_items.clear()
        self.temp_add_items.clear()
        self._show_empty_canvas_hint()

        self.lbl_filename.setText("Файл: -")
        self.lbl_size.setText("Размер: -")
        self.lbl_wings_count.setText("Крыльев: 0")
        self._update_wings_table()
        self.wing_guide.set_active_point(None)
        self._update_analysis_widget()
        self._update_interpretation_widgets()
        self._update_batch_widget()
        self._update_tps_source_banner()
        self._update_files_stats()
        self._update_split_bar_counter()
        self._set_edit_mode(EditMode.VIEW)
        if hasattr(self, "split_bar"):
            self.split_bar.setVisible(False)

    def _append_image_paths(
        self,
        image_paths: List[Path],
        insert_after_path: Optional[str] = None,
        check_new: bool = True,
        uncheck_source: bool = False,
    ) -> List[str]:
        """Добавить новые изображения в текущий список файлов без очистки уже открытых."""
        insert_row = self.file_list.count()
        if insert_after_path is not None:
            target_after = str(insert_after_path)
            for row in range(self.file_list.count()):
                it = self.file_list.item(row)
                if it is not None and str(it.data(Qt.UserRole)) == target_after:
                    if uncheck_source:
                        it.setCheckState(Qt.Unchecked)
                    insert_row = row + 1
                    break

        result_paths: List[str] = []
        self.file_list.blockSignals(True)
        try:
            for p in image_paths:
                img_path = Path(p)
                path_str = str(img_path)
                if path_str in self.images:
                    if check_new:
                        for row in range(self.file_list.count()):
                            it = self.file_list.item(row)
                            if it is not None and str(it.data(Qt.UserRole)) == path_str:
                                it.setCheckState(Qt.Checked)
                                break
                    result_paths.append(path_str)
                    continue

                img_data = ImageData(path=img_path, dpi=read_image_dpi(img_path))
                self.images[path_str] = img_data

                self._load_tps_for_image(img_data, self._find_tps_for_image(img_path))

                has_data = "✓" if img_data.wings else "○"
                item = QListWidgetItem(f"{has_data} {insert_row + 1}) {img_path.name}")
                item.setData(Qt.UserRole, path_str)
                item.setToolTip(img_path.name)
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked if check_new else Qt.Unchecked)
                self.file_list.insertItem(insert_row, item)
                insert_row += 1
                result_paths.append(path_str)
        finally:
            self.file_list.blockSignals(False)

        self._last_checked_paths = tuple(self._get_checked_file_paths())
        self._merged_colony_custom_name = ""
        self._refresh_file_list_labels()
        self._update_batch_widget()
        return result_paths

    def _restore_sample_modes(self):
        image = self.current_image
        if image is None or self.single_wing_mode:
            return
        # У новой пробы режим ещё не выбран. При возврате к ней берём её собственные настройки.
        if not hasattr(image, "science_mode"):
            if image.caste == "worker":
                image.caste = self.caste
            image.science_mode = self.science_mode
        self.caste = image.caste
        self.science_mode = image.science_mode
        self.analysis_widget.set_caste(self.caste, refresh=False)
        self.analysis_widget.set_science_mode(self.science_mode, refresh=False)

    def _load_current_image(self):
        """Загрузить текущее изображение (тайловый 1:1 рендеринг для длинных и крупных сканов)."""
        item = self.file_list.currentItem()
        if not item:
            return

        path = item.data(Qt.UserRole)
        if path not in self.images:
            return

        self.current_image = self.images[path]
        self._restore_sample_modes()
        self._update_tps_source_banner()

        self._cancel_adding()
        self.split_regions.clear()
        self.split_region_items.clear()
        self.selected_wing_idx = -1
        if hasattr(self, "view") and hasattr(self.view, "cancel_drawing"):
            self.view.cancel_drawing()
        self.pixmap_items.clear()
        self.pixmap_item = None
        self.point_items.clear()
        self.wing_labels.clear()
        self.bbox_items.clear()
        self.measurement_lines.clear()
        self.scene.clear()

        if _coordinates_only(self.current_image.path):
            self._current_display_is_proxy = False
            text_item = QGraphicsTextItem()
            text_item.setHtml(
                "<div style='background-color:#ffffff; border:2px dashed #74c0fc; border-radius:12px; "
                "padding:24px; text-align:center; color:#1864ab; font-family:Arial;'>"
                f"<h3 style='margin:0 0 10px 0;'>📂 {html.escape(self.current_image.path.name)}</h3>"
                "<p style='font-size:14px; color:#222222; margin:0;'>"
                "Проба содержит координаты крыльев без изображения скана. "
                "Результаты доступны во вкладках «Анализ», «Графики» и «Интерпретация»."
                "</p></div>"
            )
            text_item.setTextWidth(620)
            self.scene.addItem(text_item)
            self.scene.setSceneRect(text_item.boundingRect().adjusted(-40, -40, 40, 40))

            self._update_split_bar_counter()
            if any(getattr(w, "analysis", None) is None for w in self.current_image.wings):
                self.current_image.analyze_all_wings()
            self._update_display()
            self.view.fit_in_view()
            self._update_analysis_widget()
            self._update_interpretation_widgets()
            return

        try:
            tiles, orig_w, orig_h, sx, sy = read_display_tiles(self.current_image.path)
            if not any(not tile[2].isNull() for tile in tiles):
                raise ValueError("Пустое изображение")
        except (OSError, ValueError):
            failed = self.current_image.path
            self.file_list.blockSignals(True)
            try:
                self.file_list.takeItem(self.file_list.currentRow())
            finally:
                self.file_list.blockSignals(False)
            self.images.pop(str(failed), None)
            self.current_image = None
            if self.file_list.count():
                self._load_current_image()
            else:
                self._reset_to_empty_state()
            self._refresh_file_list_labels()
            self._update_batch_widget()
            self.statusBar().showMessage(f"Скан «{failed.name}» повреждён или не читается.", 15000)
            return
        self.current_image.width = orig_w
        self.current_image.height = orig_h
        self.current_image.dpi = read_image_dpi(self.current_image.path)
        self._current_display_is_proxy = (sx > 1.001 or sy > 1.001)

        for x_orig, y_orig, pm in tiles:
            pm_item = QGraphicsPixmapItem(pm)
            pm_item.setPos(x_orig, y_orig)
            pm_item.setZValue(-1000)
            pm_item.setShapeMode(QGraphicsPixmapItem.BoundingRectShape)
            if sx != 1.0 or sy != 1.0:
                pm_item.setTransform(QTransform.fromScale(sx, sy))
            self.scene.addItem(pm_item)
            self.pixmap_items.append(pm_item)

        self.pixmap_item = self.pixmap_items[0] if self.pixmap_items else None
        self.scene.setSceneRect(0, 0, orig_w, orig_h)

        self._update_split_bar_counter()

        preserve_aek_subpixel = (
            getattr(self.current_image, "_aek_imported", False)
            and not self.current_image.is_modified
            and bool(self.current_image.wings)
            and all(getattr(w, "analysis", None) is not None for w in self.current_image.wings)
        )
        if not preserve_aek_subpixel:
            self.current_image.analyze_all_wings()

        self._update_display()
        self.view.fit_in_view()

        self._update_analysis_widget()
        self._update_interpretation_widgets()
        if self.current_image.tps_load_warning:
            self.statusBar().showMessage(self.current_image.tps_load_warning, 15000)

    def _transform_current_image_orientation(self, mode: str):
        """Сохранить новую ориентацию скана и координат одним действием."""
        if self._recognition_busy() or (self.split_worker is not None and self.split_worker.isRunning()):
            self.statusBar().showMessage("Дождитесь завершения фоновой обработки")
            return
        source_image = self.current_image
        if not source_image or mode not in TRANSFORMS:
            return
        if not self._check_scan_version(source_image):
            return
        source = source_image.path
        if _coordinates_only(source) or not source.is_file():
            self.statusBar().showMessage("Для поворота нужен файл изображения")
            return

        _, suffix, label = TRANSFORMS[mode]
        source_tps = self._find_tps_for_image(source)
        protected_tps = source_tps is not None and self._is_foreign_tps(source_image, source_tps)
        if source_image.landmark_mode == 19 and not self._check_feature("landmarks_19"):
            return
        try:
            original_tps_hash = tps_fingerprint(source_tps) if source_tps else None
        except OSError:
            self.statusBar().showMessage("Не удалось прочитать исходную разметку.")
            return
        make_copy = False
        if protected_tps:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Question)
            box.setWindowTitle("Поворот или отражение скана")
            box.setText(
                f"У скана «{source.name}» есть защищённая разметка. "
                "Можно открыть копию в новой ориентации или изменить исходные файлы с резервными копиями."
            )
            action = "отражённую" if mode == "fliph" else "повёрнутую"
            copy_button = box.addButton(f"Сохранить {action} копию", QMessageBox.AcceptRole)
            overwrite_label = "Отразить" if mode == "fliph" else "Повернуть"
            overwrite_button = box.addButton(
                f"{overwrite_label} файл и обновить .tps (с .bak)", QMessageBox.ActionRole
            )
            overwrite_button.setEnabled(not bool(source_image.tps_load_warning))
            box.addButton("Отмена", QMessageBox.RejectRole)
            box.setDefaultButton(copy_button)
            box.exec_()
            if box.clickedButton() not in (copy_button, overwrite_button):
                return
            make_copy = box.clickedButton() is copy_button

        destination = unused_copy_path(source, suffix) if make_copy else source
        target_tps = (None if make_copy else source_tps) or neighboring_tps_path(destination)
        if not source_tps and source_image.wings and tps_reserved_by_sibling(destination, target_tps):
            self.statusBar().showMessage("Имя файла TPS занято разметкой другого скана.")
            return
        updated = copy.deepcopy(source_image)
        updated.path = destination
        updated.measurement_source = None
        updated.is_external_tps = False
        updated.ignore_external_tps = False
        updated.external_tps_fingerprint = None
        updated.tps_load_warning = ""
        updated.tps_preserve_precision = True
        updated.is_modified = False

        QApplication.setOverrideCursor(Qt.WaitCursor)
        error = None
        try:
            with tempfile.TemporaryDirectory(prefix=".neurowings-", dir=destination.parent) as temp:
                staging = Path(temp)
                staged_image = staging / destination.name
                stage_orientation(updated, source, staged_image, mode)
                files = [(staged_image, destination)]
                staged_tps = staging / target_tps.name
                needs_lab = False
                if updated.wings or (source_tps and not source_image.tps_load_warning):
                    needs_lab = self._tps_write_requires_lab(updated, target_tps)
                    if needs_lab and not self._check_feature("landmarks_19"):
                        return
                    save_tps_from_image(updated, staged_tps, integer_pixels=False)
                    files.append((staged_tps, target_tps))
                save_project(updated, staged_tps, image_source=staged_image)
                files.append((staged_tps.with_suffix(".nw.json"), project_path_for_write(updated, target_tps)))

                if needs_lab and not self._check_feature("landmarks_19"):
                    return
                check_access = require_tps19_write_access if needs_lab else None
                if not make_copy:
                    current_tps = self._find_tps_for_image(source)
                    if current_tps != source_tps or (current_tps and tps_fingerprint(current_tps) != original_tps_hash):
                        raise OSError("Разметка на диске изменилась. Откройте скан заново и повторите действие.")
                    backup_once(source)
                    if source_tps:
                        backup_once(source_tps, check_access=check_access)
                install_orientation(files, staging, preserve_originals=not make_copy, check_access=check_access)
                remember_scan_version(updated)
        except Tps19LicenseError as exc:
            self.statusBar().showMessage(str(exc))
            return
        except (OSError, ValueError) as exc:
            error = exc
        finally:
            QApplication.restoreOverrideCursor()

        if error is not None:
            QMessageBox.warning(self, "Поворот изображения", f"Не удалось сохранить скан:\n{error}")
            return

        if make_copy:
            self._append_image_paths([destination], insert_after_path=str(source), check_new=False)
            self._select_file_list_path(str(destination))
        else:
            self.images[str(destination)] = updated
            self._discard_edit_history({str(source)})
            evict_image_cache(source)
        self._load_current_image()
        self._refresh_file_list_labels()
        self._update_batch_widget()
        self.statusBar().showMessage(f"Скан «{destination.name}» {label}. Разметка сохранена вместе со сканом.")

    def _rotate_current_image_ccw(self):
        self._transform_current_image_orientation("ccw90")

    def _rotate_current_image_cw(self):
        self._transform_current_image_orientation("cw90")

    def _rotate_current_image_180(self):
        self._transform_current_image_orientation("rot180")

    def _flip_current_image_h(self):
        self._transform_current_image_orientation("fliph")

    # --- Инструмент «Ножницы» (EditMode.SPLIT): разбивка общего скана на семьи ---

    def _set_split_controls_enabled(self, enabled: bool):
        """Включить или отключить кнопки панели Ножниц на время работы фонового воркера."""
        for attr in ("btn_split_auto", "btn_split_grid_h", "btn_split_grid_v", "btn_split_clear"):
            ctrl = getattr(self, attr, None)
            if ctrl is not None:
                ctrl.setEnabled(enabled)
        btn_apply = getattr(self, "btn_split_apply", None)
        if btn_apply is not None:
            btn_apply.setEnabled(enabled and len(self.split_regions) > 0)

    def _update_split_bar_counter(self):
        """Обновить счётчик областей и доступность кнопки нарезки."""
        count = len(self.split_regions)
        split_running = bool(getattr(self, "split_worker", None) and self.split_worker.isRunning())
        if hasattr(self, "btn_split_apply"):
            self.btn_split_apply.setText(f"✂ Разрезать ({count})")
            self.btn_split_apply.setEnabled(count > 0 and not split_running)

    def _clamp_split_coords(self, x1: float, y1: float, x2: float, y2: float) -> Tuple[float, float, float, float]:
        nx1, nx2 = min(float(x1), float(x2)), max(float(x1), float(x2))
        ny1, ny2 = min(float(y1), float(y2)), max(float(y1), float(y2))
        if self.current_image and self.current_image.width > 0 and self.current_image.height > 0:
            w = float(self.current_image.width)
            h = float(self.current_image.height)
            nx1 = max(0.0, min(w, nx1))
            nx2 = max(0.0, min(w, nx2))
            ny1 = max(0.0, min(h, ny1))
            ny2 = max(0.0, min(h, ny2))
        return nx1, ny1, nx2, ny2

    def _sync_split_ui(self):
        """Перестроить элементы SplitRegionItem на сцене по self.split_regions."""
        for item in self.split_region_items:
            try:
                if item.scene() is self.scene:
                    self.scene.removeItem(item)
            except RuntimeError:
                pass
        self.split_region_items.clear()

        visible = (self.edit_mode == EditMode.SPLIT)
        for idx, reg in enumerate(self.split_regions):
            item = SplitRegionItem(
                reg.x1, reg.y1, reg.x2, reg.y2,
                region_idx=idx,
                name=reg.name or f"Семья_{idx + 1}",
            )
            item.setVisible(visible)
            self.scene.addItem(item)
            self.split_region_items.append(item)

        self._update_split_bar_counter()
        if hasattr(self.view, "_sync_minimap"):
            self.view._sync_minimap()

    def _on_split_region_created(self, x1: float, y1: float, x2: float, y2: float):
        """Обработка создания новой области резки на сцене."""
        if not self.current_image:
            return
        cx1, cy1, cx2, cy2 = self._clamp_split_coords(x1, y1, x2, y2)
        if (cx2 - cx1) < 15 or (cy2 - cy1) < 15:
            return
        name = f"Семья_{len(self.split_regions) + 1}"
        self.split_regions.append(SplitRegion(cx1, cy1, cx2, cy2, name=name))
        self._sync_split_ui()
        self.statusBar().showMessage(
            f"Добавлена область #{len(self.split_regions)} ({name}). Всего областей: {len(self.split_regions)}"
        )

    def _on_split_region_changed(self, region_idx: int, x1: float, y1: float, x2: float, y2: float):
        """Обработка перемещения или изменения размера области резки."""
        if not (0 <= region_idx < len(self.split_regions)):
            return
        cx1, cy1, cx2, cy2 = self._clamp_split_coords(x1, y1, x2, y2)
        reg = self.split_regions[region_idx]
        reg.x1, reg.y1, reg.x2, reg.y2 = cx1, cy1, cx2, cy2
        if 0 <= region_idx < len(self.split_region_items):
            item = self.split_region_items[region_idx]
            try:
                if hasattr(item, "set_scene_bounds"):
                    item.set_scene_bounds(cx1, cy1, cx2, cy2)
                item.update_label(region_idx, reg.name)
            except RuntimeError:
                pass
        self._update_split_bar_counter()
        if hasattr(self.view, "_sync_minimap"):
            self.view._sync_minimap()

    def _on_split_region_delete(self, region_idx: int):
        """Удалить область резки по индексу."""
        if not (0 <= region_idx < len(self.split_regions)):
            return
        del self.split_regions[region_idx]
        self._sync_split_ui()

    def _on_split_region_rename(self, region_idx: int):
        """Переименовать область резки (название семьи/улья)."""
        if not (0 <= region_idx < len(self.split_regions)):
            return
        reg = self.split_regions[region_idx]
        new_name, ok = QInputDialog.getText(
            self,
            "Название семьи",
            f"Введите номер или название для области #{region_idx + 1} (например: №Б, №28, Улей_5):",
            text=reg.name or f"Семья_{region_idx + 1}",
        )
        if ok:
            cleaned = new_name.strip()
            if cleaned:
                reg.name = cleaned
                self._sync_split_ui()

    def _clear_split_regions(self, update_ui: bool = True):
        """Очистить все области резки на сцене."""
        self.split_regions.clear()
        for item in self.split_region_items:
            try:
                if item.scene() is self.scene:
                    self.scene.removeItem(item)
            except RuntimeError:
                pass
        self.split_region_items.clear()
        if update_ui:
            self._update_split_bar_counter()
            if hasattr(self.view, "_sync_minimap"):
                self.view._sync_minimap()

    def _apply_split_grid(self, orientation: str):
        """Разметить текущий скан регулярной сеткой полос или колонок."""
        if not self.current_image or self.current_image.width <= 0 or self.current_image.height <= 0:
            self.statusBar().showMessage("Сначала откройте изображение для разбивки сеткой")
            return
        count = int(self.spin_split_count.value())
        w = int(self.current_image.width)
        h = int(self.current_image.height)
        self.split_regions = list(generate_grid_regions(w, h, count, orientation=orientation))
        self._sync_split_ui()
        kind_ru = "горизонтальных полос" if orientation == "horizontal" else "вертикальных колонок"
        self.lbl_split_hint.setText(
            f"Создана сетка: {len(self.split_regions)} {kind_ru}. "
            "Подвиньте границы рамок мышкой при необходимости, двойной клик - переименовать семью."
        )

    def _auto_detect_split_regions(self):
        """Автоматически найти области семей на общем скане по белым зазорам."""
        if not self.current_image or not self.current_image.path or not self.current_image.path.exists():
            self.statusBar().showMessage("Сначала откройте существующий файл скана")
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            info = detect_family_regions(self.current_image.path)
        except Exception as exc:
            QMessageBox.warning(self, "Авто-поиск семей", f"Не удалось проанализировать скан:\n{exc}")
            return
        finally:
            QApplication.restoreOverrideCursor()

        regions = list(info.get("regions") or [])
        self.split_regions = regions
        self._sync_split_ui()

        suggested_rot = info.get("suggested_rotation", "none") or "none"
        rot_idx = self.combo_split_rotation.findData(suggested_rot)
        if rot_idx >= 0:
            self.combo_split_rotation.setCurrentIndex(rot_idx)

        hint_orient = str(info.get("orientation_hint", "") or "").strip()
        if hint_orient and not hint_orient.endswith((".", "!", "?")):
            hint_orient += "."
        axis = info.get("axis")

        if axis == "none":
            msg = (
                "Автоматические зазоры между семьями не найдены - предложена область всего скана "
                "(можно обвести семьи вручную мышкой или выбрать сетку «≡ Полосы» / «||| Колонки»)."
            )
            if hint_orient:
                msg += f" {hint_orient}"
        elif regions:
            msg = f"✨ Найдено областей семей: {len(regions)}."
            if hint_orient:
                msg += f" {hint_orient}"
            msg += " Проверьте рамки (двойной клик - переименовать) и нажмите «✂ Разрезать»."
        else:
            msg = (
                "Белые зазоры между семьями не обнаружены автоматически. "
                "Обведите семьи рамками вручную или воспользуйтесь кнопками «≡ Полосы» / «||| Колонки»."
            )
        self.lbl_split_hint.setText(msg)
        self.statusBar().showMessage(msg)

    def _apply_split_regions(self):
        """Запустить фоновую нарезку выбранных областей семей в отдельные файлы."""
        if not self.current_image or not self.current_image.path or not self.current_image.path.exists():
            self.statusBar().showMessage("Сначала откройте файл скана")
            return
        if not self.split_regions:
            self.statusBar().showMessage("Сначала выделите хотя бы одну область семьи на скане")
            return
        if self._recognition_busy():
            self.statusBar().showMessage("Дождитесь завершения распознавания изображений")
            return
        if getattr(self, "split_worker", None) and self.split_worker.isRunning():
            self.statusBar().showMessage("Нарезка скана уже выполняется")
            return
        if self.current_image.landmark_mode == 19 and not self._check_feature("landmarks_19"):
            return

        rot_mode = self.combo_split_rotation.currentData() or "none"
        auto_proc = self.chk_split_auto_process.isChecked()
        self._split_source = (str(self.current_image.path), self.current_image.landmark_mode,
                              self.current_image.is_mirrored)
        self._split_auto_process = auto_proc

        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, len(self.split_regions))
        self.progress_bar.setValue(0)
        self._set_split_controls_enabled(False)

        self.split_worker = SplitWorker(
            self.current_image.path,
            copy.deepcopy(self.split_regions),
            rotation_mode=rot_mode,
            wings=copy.deepcopy(self.current_image.wings),
        )
        self.split_worker.progress.connect(self._on_progress)
        self.split_worker.finished.connect(self._on_split_finished)
        self.split_worker.error.connect(self._on_split_error)
        self.split_worker.start()

    def _disconnect_scan_worker(self, worker):
        if worker is self.split_worker:
            slots = self._on_progress, self._on_split_finished, self._on_split_error
        else:
            slots = self._on_recognition_progress, self._on_finished, self._on_error
        for signal, slot in zip((worker.progress, worker.finished, worker.error), slots):
            try:
                signal.disconnect(slot)
            except TypeError:
                # Поток мог завершиться до подключения всех сигналов.
                pass

    def _finish_split_worker(self):
        worker = self.split_worker
        if worker is not None:
            # finished(list) и error испускаются ещё внутри run().
            self._disconnect_scan_worker(worker)
            worker.wait()
            self.split_worker = None
        self.progress_bar.setVisible(False)
        self._set_split_controls_enabled(True)

    def _on_split_finished(self, created_items):
        """Завершение фоновой нарезки скана: сохранение перенесённых TPS и добавление файлов в список."""
        if self._closing:
            return
        self._finish_split_worker()
        if self._split_source is not None:
            src_path_str, source_mode, source_mirrored = self._split_source
        elif self.current_image is not None:
            src_path_str, source_mode = str(self.current_image.path), self.current_image.landmark_mode
            source_mirrored = self.current_image.is_mirrored
        else:
            src_path_str, source_mode, source_mirrored = None, 8, False
        auto_proc = self._split_auto_process
        self._split_source = None
        self._split_auto_process = False

        if not created_items:
            self.statusBar().showMessage("Не создано ни одного файла семьи")
            return

        created_paths: List[Path] = []
        skipped_tps19 = 0
        for out_path_raw, transferred_wings in created_items:
            out_path = Path(out_path_raw)
            created_paths.append(out_path)
            if transferred_wings or source_mirrored:
                try:
                    w_img, h_img = image_size(out_path)
                except Exception:
                    w_img, h_img = 0, 0
                if w_img <= 0 or h_img <= 0:
                    continue
                valid_wings = []
                for w in transferred_wings:
                    pts = w.get_active_points()
                    if len(pts) == NUM_POINTS and all(
                        math.isfinite(x) and math.isfinite(y) for x, y in pts
                    ):
                        valid_wings.append(w)
                if not valid_wings and not source_mirrored:
                    continue
                tmp_img = ImageData(
                    path=out_path,
                    wings=valid_wings,
                    width=w_img,
                    height=h_img,
                    dpi=read_image_dpi(out_path),
                    is_mirrored=source_mirrored,
                )
                if valid_wings and source_mode == 19 and all(len(w.points_19) == 19 for w in transferred_wings):
                    tmp_img.landmark_mode = 19
                    tmp_img.tps19_format = None
                tmp_img.analyze_all_wings()
                try:
                    tps_path = neighboring_tps_path(out_path)
                    if tps_path.exists() or tps_path.with_suffix(".nw.json").exists():
                        continue
                    if project_path_for_write(tmp_img, tps_path).exists():
                        continue
                    if not valid_wings:
                        # Для следующего распознавания помним ориентацию пустого фрагмента.
                        save_project(tmp_img, tps_path)
                        continue
                    if tmp_img.landmark_mode == 19:
                        if not self._check_feature("landmarks_19"):
                            skipped_tps19 += 1
                            continue
                    else:
                        self._snap_wings_to_integer_pixels(tmp_img, include_gt=True)
                    save_tps_from_image(tmp_img, tps_path)
                    save_project(tmp_img, tps_path)
                except Tps19LicenseError:
                    skipped_tps19 += 1
                except Exception:
                    pass

        added_paths = self._append_image_paths(
            created_paths,
            insert_after_path=src_path_str,
            check_new=True,
            uncheck_source=True,
        )

        still_on_src = (
            self.current_image is None
            or (src_path_str is not None and str(self.current_image.path) == src_path_str)
        )
        if still_on_src:
            self._clear_split_regions(update_ui=True)
            self._set_edit_mode(EditMode.VIEW)
            if added_paths:
                first_path = added_paths[0]
                self.file_list.blockSignals(True)
                try:
                    for row in range(self.file_list.count()):
                        it = self.file_list.item(row)
                        if it is not None and str(it.data(Qt.UserRole)) == first_path:
                            self.file_list.setCurrentRow(row)
                            break
                finally:
                    self.file_list.blockSignals(False)
                self._load_current_image()

        if skipped_tps19:
            self.statusBar().showMessage(
                f"Создано сканов: {len(created_items)}. Для {skipped_tps19} из них "
                "разметка на 19 точек не сохранена: требуется тариф Lab."
            )
            return
        self.statusBar().showMessage(
            f"✂ Создано файлов семей: {len(created_items)} (отмечены ✓ в списке слева). "
            "Нажмите «⚡ Обработать» для распознавания!"
        )

        if auto_proc and added_paths:
            self._process_images([Path(p) for p in added_paths])

    def _on_split_error(self, msg: str):
        """Обработка ошибки нарезки скана."""
        if self._closing:
            return
        self._finish_split_worker()
        self._split_source = None
        self._split_auto_process = False
        QMessageBox.warning(self, "Разбивка скана (Ножницы)", f"Не удалось разрезать скан:\n{msg}")

    def _prev_file(self):
        """Предыдущий файл"""
        row = self.file_list.currentRow()
        if row > 0:
            self.file_list.blockSignals(True)
            try:
                self.file_list.setCurrentRow(row - 1)
            finally:
                self.file_list.blockSignals(False)
            self._load_current_image()

    def _next_file(self):
        """Следующий файл"""
        row = self.file_list.currentRow()
        if row < self.file_list.count() - 1:
            self.file_list.blockSignals(True)
            try:
                self.file_list.setCurrentRow(row + 1)
            finally:
                self.file_list.blockSignals(False)
            self._load_current_image()

    def _select_all_files(self):
        """Выбрать все файлы"""
        self.file_list.blockSignals(True)
        try:
            for i in range(self.file_list.count()):
                it = self.file_list.item(i)
                if it is not None:
                    it.setCheckState(Qt.Checked)
        finally:
            self.file_list.blockSignals(False)
        if self.single_wing_mode:
            self._on_file_item_changed(None)
        else:
            self._last_checked_paths = tuple(self._get_checked_file_paths())

    def _deselect_all_files(self):
        """Снять выбор со всех файлов"""
        self.file_list.blockSignals(True)
        try:
            for i in range(self.file_list.count()):
                it = self.file_list.item(i)
                if it is not None:
                    it.setCheckState(Qt.Unchecked)
        finally:
            self.file_list.blockSignals(False)
        if self.single_wing_mode:
            self._on_file_item_changed(None)
        else:
            self._last_checked_paths = tuple(self._get_checked_file_paths())

    def _on_file_item_changed(self, item=None):
        """Пересчитать объединённую семью при изменении галочек ✓ в списке файлов."""
        checked = tuple(self._get_checked_file_paths())
        if checked == self._last_checked_paths:
            return
        self._last_checked_paths = checked
        self._merged_colony_custom_name = ""
        if self.single_wing_mode:
            self._update_analysis_widget()
            self._update_interpretation_widgets()
            self._update_batch_widget()

    def _update_files_stats(self):
        """Обновить статистику файлов"""
        total = self.file_list.count()
        with_data = sum(1 for d in self.images.values() if d.wings)
        self.lbl_files_stats.setText(f"Готово: {with_data} из {total}")

    def _refresh_batch_table(self):
        """Обновить сводную таблицу"""
        for img_data in self.images.values():
            if img_data.wings:
                self.analysis_widget.calculate_analysis_results(img_data, target_breed=self.target_breed)
        self._update_batch_widget()

    def _on_display_toggle(self, checked):
        """Переключение отображения"""
        self.show_gt = self.chk_gt.isChecked()
        self.show_yolo = self.chk_yolo_raw.isChecked()
        self.show_stage1 = self.chk_stage1.isChecked()
        self.show_stage2 = self.chk_stage2.isChecked()
        self.show_bboxes = self.chk_bbox.isChecked()
        self.show_measurement_lines = self.chk_measurement.isChecked()

        if self.current_image:
            self._update_display()

    def _sync_point_selection(self):
        """Показывать фактические модели. Для разнородной разметки нет общего выбора."""
        wings = self.current_image.wings if self.current_image else []
        for idx, group in enumerate(self.point_model_groups):
            sources = {w.point_sources[idx] if idx < len(w.point_sources) else None for w in wings}
            selected = next(iter(sources)) if len(sources) == 1 else None
            group.setExclusive(False)
            for button in group.buttons():
                button.setChecked(button.property("model_type") == selected)
            group.setExclusive(True)

    def _on_point_model_changed(self, button):
        if self.current_image:
            self._change_point_sources(
                [self.current_image], {button.property("point_idx"): button.property("model_type")},
            )

    def _get_point_model_selection(self):
        return [group.checkedButton().property("model_type") if group.checkedButton() else None
                for group in self.point_model_groups]

    def _apply_point_selection(self, scope: str):
        targets = self.images.values() if scope == "all" else [self.current_image]
        self._change_point_sources(targets, dict(enumerate(self._get_point_model_selection())))

    def _set_all_points_model(self, model_type: str):
        """Переключить все точки выбранного крыла или всей пробы."""
        if self.current_image:
            self._change_point_sources(
                [self.current_image], dict.fromkeys(range(NUM_POINTS), model_type),
                selected_row=self.wings_table.currentRow(),
            )

    def _change_point_sources(self, images, selection, selected_row=-1):
        changed = False
        missing = False
        for image in images:
            if not image or not image.wings:
                continue
            wings = image.wings
            if 0 <= selected_row < len(wings):
                wings = [wings[selected_row]]
            edited = False
            for wing in wings:
                moved = False
                for idx, model in selection.items():
                    if not model or idx >= len(wing.point_sources) or wing.point_sources[idx] == model:
                        continue
                    if len(getattr(wing, "points_" + model, ())) != NUM_POINTS:
                        missing = True
                        continue
                    wing.point_sources[idx] = model
                    if model in ("yolo", "stage1", "stage2") and idx < len(wing.points):
                        wing.points[idx].is_manual = False
                    moved = True
                if moved:
                    wing.apply_p4_style(self.p4_style)
                    edited = True
            if edited:
                image.is_modified = True
                image.analyze_all_wings()
                self._auto_save_tps(image)
                changed = True
        if changed:
            if self.current_image:
                self._update_display()
            self._update_analysis_widget()
            self._update_interpretation_widgets()
            self._update_batch_widget()
        else:
            self._sync_point_selection()
        if missing:
            self.statusBar().showMessage("У выбранной модели нет результата. Сохранён текущий источник.")

    def _update_display(self, rebuild_table: bool = True):
        """Обновить отображение на сцене"""
        if not self.current_image:
            return

        for item in self.point_items:
            try:
                if item.scene() is self.scene:
                    self.scene.removeItem(item)
            except RuntimeError:
                pass
        self.point_items.clear()

        for label in self.wing_labels:
            try:
                if label.scene() is self.scene:
                    self.scene.removeItem(label)
            except RuntimeError:
                pass
        self.wing_labels.clear()

        for bbox in self.bbox_items:
            try:
                if bbox.scene() is self.scene:
                    self.scene.removeItem(bbox)
            except RuntimeError:
                pass
        self.bbox_items.clear()

        for line in self.measurement_lines:
            try:
                if line.scene() is self.scene:
                    self.scene.removeItem(line)
            except RuntimeError:
                pass
        self.measurement_lines.clear()

        if _coordinates_only(self.current_image.path) and self.pixmap_item is None:
            if rebuild_table:
                self._update_wings_table()
            self.lbl_filename.setText(f"Файл: {self.current_image.path.name}")
            self.lbl_size.setText(f"без скана ({self.current_image.path.suffix.lower()})")
            total_wings = len(self.current_image.wings)
            enabled_wings = [w for w in self.current_image.wings if w.is_enabled and not w.template_points_pending]
            identified = sum(1 for w in enabled_wings if w.analysis and w.analysis.is_identified)
            self.lbl_wings_count.setText(f"Крыльев: {len(enabled_wings)}/{total_wings} (✓{identified})")
            return

        # Размер точек строго соответствует настройке (по умолчанию radius=1 px -> диаметр 2 px),
        # чтобы точки не перекрывали перекрестья жилок крыла.
        # Для длинных лент (например, 1944x39375) масштаб подписи [1]..[N] считаем по меньшей стороне
        # и ограничиваем сверху, чтобы номер крыла не раздувался поверх жилок.
        img_w = int(self.current_image.width or 0)
        img_h = int(self.current_image.height or 0)
        short_dim = min(img_w, img_h) if (img_w > 0 and img_h > 0) else max(img_w, img_h, 1000)
        scan_scale = max(1.0, short_dim / 1500.0)
        eff_radius = float(self.point_radius)
        eff_point_font = 7
        eff_wing_font = max(14, min(32, int(round(16 * (0.75 + 0.25 * scan_scale)))))

        for wing_idx, wing in enumerate(self.current_image.wings):
            cx, cy = wing.get_center()
            active_points = wing.get_active_points()
            valid_ys = [py for px, py in active_points if math.isfinite(px) and math.isfinite(py) and not (px == 0 and py == 0)]
            if wing.bbox:
                y_top = min(wing.bbox.y1, min(valid_ys) if valid_ys else wing.bbox.y1)
            elif valid_ys:
                y_top = min(valid_ys)
            else:
                y_top = cy - 40

            is_ok = (wing.analysis.is_identified if wing.analysis else False) and getattr(wing, "is_enabled", True)
            wing_label = WingLabelItem(wing_idx, cx, cy, is_ok, y_top=y_top, font_size=eff_wing_font)
            if not getattr(wing, "is_enabled", True):
                wing_label.setOpacity(0.45)
            self.scene.addItem(wing_label)
            self.wing_labels.append(wing_label)

            # BBOX
            if self.show_bboxes and wing.bbox:
                bbox_item = BBoxItem(wing.bbox.x1, wing.bbox.y1, wing.bbox.x2, wing.bbox.y2, wing_idx)
                self.scene.addItem(bbox_item)
                self.bbox_items.append(bbox_item)

            # Линии измерений
            if self.show_measurement_lines and len(wing.points) == 8:
                self._draw_measurement_lines(active_points, wing.analysis, wing.bbox)

            problem_points = wing.analysis.problem_points if wing.analysis else []
            review = review_points(wing)

            if active_points:
                for point_idx in range(min(8, len(active_points))):
                    px, py = active_points[point_idx]
                    if not math.isfinite(px) or not math.isfinite(py):
                        continue
                    if px == 0 and py == 0 and all(apx == 0 and apy == 0 for apx, apy in active_points):
                        continue
                    is_problem = point_idx in problem_points

                    source = wing.point_sources[point_idx] if point_idx < len(wing.point_sources) else 'stage2'

                    if self._custom_point_color_set or not self.expert_mode:
                        point_color = self.point_color
                    elif source == 'yolo':
                        point_color = COLOR_YOLO
                    elif source == 'stage1':
                        point_color = COLOR_STAGE1
                    elif source == 'stage2':
                        point_color = COLOR_STAGE2
                    elif source == 'gt':
                        point_color = COLOR_GT
                    else:
                        point_color = self.point_color

                    global_idx = wing_idx * 8 + point_idx
                    pt_item = PointItem(
                        px, py, global_idx, wing_idx, point_idx,
                        radius=eff_radius, color=point_color,
                        is_problem=is_problem, source_type=source,
                        text_size=eff_point_font,
                    )
                    if point_idx in review:
                        pt_item.setToolTip(review[point_idx])
                        pt_item.label.setText(f"{point_idx + 1}?")
                        pt_item.label.setBrush(QColor("#b44900"))
                    if not getattr(wing, "is_enabled", True):
                        pt_item.setOpacity(0.45)
                    pt_item.setZValue(200)

                    self.scene.addItem(pt_item)
                    self.point_items.append(pt_item)

            # Оверлеи для сравнения моделей
            if self.show_yolo and hasattr(wing, 'points_yolo') and wing.points_yolo:
                for point_idx, point in enumerate(wing.points_yolo[:8]):
                    source = wing.point_sources[point_idx] if point_idx < len(wing.point_sources) else 'stage2'
                    if source == 'yolo':
                        continue
                    pt_item = PointItem(
                        point.x, point.y, -100, wing_idx, point_idx,
                        radius=self.point_radius * 0.7, color=COLOR_YOLO,
                        is_problem=False, source_type='yolo_compare'
                    )
                    pt_item.setOpacity(0.5)
                    pt_item.setZValue(90)
                    self.scene.addItem(pt_item)
                    self.point_items.append(pt_item)

            if self.show_stage1 and hasattr(wing, 'points_stage1') and wing.points_stage1:
                for point_idx, point in enumerate(wing.points_stage1[:8]):
                    source = wing.point_sources[point_idx] if point_idx < len(wing.point_sources) else 'stage2'
                    if source == 'stage1':
                        continue
                    pt_item = PointItem(
                        point.x, point.y, -100, wing_idx, point_idx,
                        radius=self.point_radius * 0.7, color=COLOR_STAGE1,
                        is_problem=False, source_type='stage1_compare'
                    )
                    pt_item.setOpacity(0.5)
                    pt_item.setZValue(90)
                    self.scene.addItem(pt_item)
                    self.point_items.append(pt_item)

            if self.show_stage2 and hasattr(wing, 'points_stage2') and wing.points_stage2:
                for point_idx, point in enumerate(wing.points_stage2[:8]):
                    source = wing.point_sources[point_idx] if point_idx < len(wing.point_sources) else 'stage2'
                    if source == 'stage2':
                        continue
                    pt_item = PointItem(
                        point.x, point.y, -100, wing_idx, point_idx,
                        radius=self.point_radius * 0.7, color=COLOR_STAGE2,
                        is_problem=False, source_type='stage2_compare'
                    )
                    pt_item.setOpacity(0.5)
                    pt_item.setZValue(90)
                    self.scene.addItem(pt_item)
                    self.point_items.append(pt_item)

            # Ground Truth (TPS) точки из points_gt (или points)
            if self.show_gt:
                gt_list = wing.points_gt if getattr(wing, 'points_gt', None) else wing.points
                if gt_list:
                    for point_idx, point in enumerate(gt_list[:8]):
                        if point_idx < len(active_points):
                            apx, apy = active_points[point_idx]
                            if math.isfinite(apx) and math.isfinite(apy) and abs(point.x - apx) < 0.1 and abs(point.y - apy) < 0.1:
                                continue
                        pt_item = PointItem(
                            point.x, point.y, -100, wing_idx, point_idx,
                            radius=self.point_radius * 0.75, color=COLOR_GT,
                            is_problem=False, source_type='gt_compare'
                        )
                        pt_item.setOpacity(0.65)
                        pt_item.setZValue(95)
                        self.scene.addItem(pt_item)
                        self.point_items.append(pt_item)

        if rebuild_table:
            self._update_wings_table()

        self.lbl_filename.setText(f"Файл: {self.current_image.path.name}")
        if getattr(self, "_current_display_is_proxy", False):
            self.lbl_size.setText(f"{self.current_image.width}×{self.current_image.height} (быстрый просмотр)")
        else:
            self.lbl_size.setText(f"{self.current_image.width}×{self.current_image.height}")

        total_wings = len(self.current_image.wings)
        enabled_wings = [w for w in self.current_image.wings if w.is_enabled and not w.template_points_pending]
        identified = sum(1 for w in enabled_wings if w.analysis and w.analysis.is_identified)
        self.lbl_wings_count.setText(f"Крыльев: {len(enabled_wings)}/{total_wings} (✓{identified})")

    def _draw_measurement_lines(self, points, analysis, bbox=None):
        """Отрисовка линий измерений"""
        if len(points) != 8 or not all(math.isfinite(x) and math.isfinite(y) for x, y in points):
            return

        p1, p2, p3, p4, p5, p6, p7, p8 = points

        line = MeasurementLineItem(p1[0], p1[1], p2[0], p2[1], QColor(0, 100, 255), 2, Qt.SolidLine)
        self.scene.addItem(line)
        self.measurement_lines.append(line)

        for (pa, pb, color, style) in [
            (p3, p4, QColor(200, 0, 200), Qt.SolidLine),
            (p5, p6, QColor(255, 50, 50), Qt.SolidLine),
            (p6, p7, QColor(180, 0, 0), Qt.SolidLine),
            (p5, p7, QColor(255, 100, 150), Qt.DashDotLine),
        ]:
            line = MeasurementLineItem(pa[0], pa[1], pb[0], pb[1], color, 2, style)
            self.scene.addItem(line)
            self.measurement_lines.append(line)

    def _update_wings_table(self):
        """Обновить таблицу крыльев справа (с чекбоксом включения в расчёт и русскими названиями пород)"""
        self._updating_wings_table = True
        try:
            self._sync_point_selection()
            if not self.current_image:
                self.wings_table.setRowCount(0)
                return

            self.wings_table.setRowCount(len(self.current_image.wings))

            readonly_flags = Qt.ItemIsSelectable | Qt.ItemIsEnabled
            check_flags = readonly_flags | Qt.ItemIsUserCheckable
            for i, wing in enumerate(self.current_image.wings):
                enabled = getattr(wing, "is_enabled", True)
                num_item = QTableWidgetItem(str(i + 1))
                num_item.setFlags(check_flags)
                num_item.setCheckState(Qt.Checked if enabled else Qt.Unchecked)
                num_item.setToolTip("Снимите галочку, чтобы временно исключить это крыло из расчёта семьи")
                self.wings_table.setItem(i, 0, num_item)

                if wing.analysis:
                    breeds_ru = format_breed_ru(wing.analysis.breeds, short=True) if wing.analysis.breeds else "-"
                    breed_item = QTableWidgetItem(breeds_ru)
                    breed_item.setFlags(readonly_flags)
                    breed_item.setToolTip(format_breed_ru(wing.analysis.breeds) if wing.analysis.breeds else "Вне стандарта чистых пород")
                    self.wings_table.setItem(i, 1, breed_item)
                    ci_item = QTableWidgetItem(f"{wing.analysis.CI:.2f}")
                    ci_item.setFlags(readonly_flags)
                    self.wings_table.setItem(i, 2, ci_item)

                    if not enabled:
                        status = "⏸"
                    elif wing.analysis.is_identified:
                        status = "✅"
                    else:
                        status = "❌"
                    status_item = QTableWidgetItem(status)
                    status_item.setFlags(readonly_flags)
                    tip = wing.analysis.invalid_reason or getattr(wing.analysis, "orientation_warning", "")
                    if tip:
                        status_item.setToolTip(tip)
                    self.wings_table.setItem(i, 3, status_item)
                else:
                    for c_idx, txt in ((1, "-"), (2, "-"), (3, "❌")):
                        it = QTableWidgetItem(txt)
                        it.setFlags(readonly_flags)
                        self.wings_table.setItem(i, c_idx, it)

            self.wings_table.viewport().update()
        finally:
            self._updating_wings_table = False

    def _on_wings_table_item_changed(self, item: QTableWidgetItem):
        """Включение/отключение крыла из расчёта по галочке в колонке 0 (без пересборки таблицы внутри слота)."""
        if self._updating_wings_table or not self.current_image or item.column() != 0:
            return
        row = item.row()
        if 0 <= row < len(self.current_image.wings):
            new_enabled = (item.checkState() == Qt.Checked)
            wing = self.current_image.wings[row]
            if getattr(wing, "is_enabled", True) != new_enabled:
                self._change_wing_selection(
                    {str(self.current_image.path): {row: new_enabled}}, rebuild_table=False
                )
                status_item = self.wings_table.item(row, 3)
                if status_item is not None:
                    if not new_enabled:
                        status = "⏸"
                    else:
                        status = "✅" if wing.analysis and wing.analysis.is_identified else "❌"
                    status_item.setText(status)

    def _on_disable_kausche_outliers_requested(self, wing_numbers: List[int]):
        """Отключить отмеченные промеры одной отменяемой правкой."""
        if self.single_wing_mode:
            wings, meta = self._collect_merged_colony()
            sources = meta["wing_sources"]
        elif self.current_image is not None:
            image = self.current_image
            wings = image.wings
            sources = [(str(image.path), image.path.name, index) for index in range(len(wings))]
        else:
            return

        changes: Dict[str, Dict[int, bool]] = {}
        for number in wing_numbers:
            index = number - 1
            if 0 <= index < len(wings) and wings[index].is_enabled and not wings[index].template_points_pending:
                path, _, local_index = sources[index]
                changes.setdefault(path, {})[local_index] = False
        self._change_wing_selection(changes)

    def _change_wing_selection(self, changes: Dict[str, Dict[int, bool]], *, rebuild_table: bool = True):
        previous = self._apply_wing_selection(changes, rebuild_table=rebuild_table)
        if previous:
            self._undo_stack.append((None, previous))
            self._undo_stack = self._undo_stack[-50:]
            self._redo_stack.clear()

    def _apply_wing_selection(self, changes: Dict[str, Dict[int, bool]], *, rebuild_table: bool = True) -> dict:
        previous = {}
        current_path = str(self.current_image.path) if self.current_image is not None else None
        for path, updates in changes.items():
            image = self.current_image if path == current_path else self.images.get(path)
            if image is None:
                continue
            for index, enabled in updates.items():
                if 0 <= index < len(image.wings) and image.wings[index].is_enabled != enabled:
                    wing = image.wings[index]
                    previous.setdefault(path, {})[index] = wing.is_enabled
                    wing.is_enabled = enabled
            if path in previous:
                tps = self._find_tps_for_image(image.path)
                if self._is_foreign_tps(image, tps) or not self._auto_save_tps(image):
                    self._save_family_project(image)

        if current_path in previous:
            self._update_display(rebuild_table=rebuild_table)
        if previous:
            self._update_analysis_widget()
            self._update_interpretation_widgets()
            self._update_batch_widget()
        return previous

    def _on_wing_selected(self, item):
        """Выбор крыла в таблице справа"""
        if item.column() == 0:
            return
        row = item.row()
        if row < 0 or not self.current_image:
            return

        self.selected_wing_idx = row

        for pt_item in self.point_items:
            pt_item.set_selected(False)

        if row < len(self.current_image.wings):
            if _coordinates_only(self.current_image.path) and self.pixmap_item is None:
                return
            for pt_item in self.point_items:
                if pt_item.wing_idx == row and pt_item.global_idx >= 0:
                    pt_item.set_selected(True)

            cx, cy = self.current_image.wings[row].get_center()
            self.view._fit_mode = False
            self.view.resetTransform()
            self.view.scale(1.6, 1.6)
            self.view._zoom = 1.6
            self.view.centerOn(cx, cy)

    def _goto_wing(self, wing_idx: int):
        """Перейти к крылу"""
        if not self.current_image or wing_idx < 0 or wing_idx >= len(self.current_image.wings):
            return
        if _coordinates_only(self.current_image.path):
            return

        self.tab_widget.setCurrentIndex(0)
        self.selected_wing_idx = wing_idx

        for pt_item in self.point_items:
            pt_item.set_selected(False)

        for pt_item in self.point_items:
            if pt_item.wing_idx == wing_idx and pt_item.global_idx >= 0:
                pt_item.set_selected(True)

        cx, cy = self.current_image.wings[wing_idx].get_center()
        self.view._fit_mode = False
        self.view.resetTransform()
        self.view.scale(1.6, 1.6)
        self.view._zoom = 1.6
        self.view.centerOn(cx, cy)

        self.wings_table.selectRow(wing_idx)

    def _goto_source_wing(self, path_str: str, wing_idx: int):
        """Перейти к крылу в указанном исходном файле (из объединённого анализа)."""
        if not path_str:
            self._goto_wing(wing_idx)
            return
        target_str = str(path_str)
        target_row = -1
        for row in range(self.file_list.count()):
            it = self.file_list.item(row)
            if it is not None and str(it.data(Qt.UserRole)) == target_str:
                target_row = row
                break
        if target_row < 0:
            return
        need_load = (
            self.current_image is None
            or str(self.current_image.path) != target_str
        )
        if self.file_list.currentRow() != target_row:
            self.file_list.blockSignals(True)
            try:
                self.file_list.setCurrentRow(target_row)
            finally:
                self.file_list.blockSignals(False)
        if need_load:
            self._load_current_image()
        self._goto_wing(wing_idx)

    def _update_status_bar(self):
        """Обновить сообщение в строке состояния (в том числе счётчик временных точек режима ADD)."""
        if self.edit_mode == EditMode.ADD:
            self.statusBar().showMessage(f"Точек: {len(self.adding_points)}/{NUM_POINTS}")
        elif self.current_image is not None:
            self.statusBar().showMessage(
                f"{self.current_image.path.name} - крыльев: {len(self.current_image.wings)}"
            )

    def _set_edit_mode(self, mode: EditMode):
        """Установить режим редактирования"""
        self.edit_mode = mode
        self.view.set_edit_mode(mode)

        self.act_mode_view.setChecked(mode == EditMode.VIEW)
        self.act_mode_edit.setChecked(mode == EditMode.EDIT)
        self.act_mode_add.setChecked(mode == EditMode.ADD)
        self.act_mode_bbox.setChecked(mode == EditMode.BBOX)
        if hasattr(self, "act_mode_split"):
            self.act_mode_split.setChecked(mode == EditMode.SPLIT)

        if hasattr(self, "split_bar"):
            self.split_bar.setVisible(mode == EditMode.SPLIT)
        for item in self.split_region_items:
            try:
                item.setVisible(mode == EditMode.SPLIT)
            except RuntimeError:
                pass

        self.lbl_mode.setText(f"Режим: {mode.value}")

        if mode == EditMode.SPLIT and self.current_image is None:
            if hasattr(self, "lbl_split_hint"):
                self.lbl_split_hint.setText("Сначала откройте общий скан со списком семей")
            self.statusBar().showMessage("Сначала откройте общий скан со списком семей")
        elif mode == EditMode.SPLIT and self.current_image is not None and hasattr(self, "lbl_split_hint"):
            if self.lbl_split_hint.text().startswith("Сначала откройте"):
                self.lbl_split_hint.setText(
                    "Обведите каждую семью прямоугольником на скане или нажмите «✨ Авто-поиск семей». "
                    "Двойной клик по рамке - переименовать семью; лишнюю рамку можно удалить через ПКМ или клавишей Delete."
                )

        if mode == EditMode.ADD:
            self.wing_guide.set_active_point(0)
        else:
            self._cancel_adding()
            self.wing_guide.set_active_point(None)

    def _on_point_clicked(self, global_idx: int, wing_idx: int, point_idx: int):
        """Клик по точке"""
        for item in self.point_items:
            item.set_selected(False)

        for point in self.point_items:
            if point.global_idx == global_idx and global_idx >= 0:
                point.set_selected(True)

        self.selected_wing_idx = wing_idx
        self.wings_table.selectRow(wing_idx)
        self.wing_guide.set_active_point(point_idx)

    def _remember_edit(self):
        if self.current_image:
            self._undo_stack.append((str(self.current_image.path), copy.deepcopy(self.current_image.wings)))
            self._undo_stack = self._undo_stack[-50:]
            self._redo_stack.clear()

    def _discard_edit_history(self, paths, *, selection_only: bool = False):
        """Убрать правки, которые ссылаются на заменённые или закрытые крылья."""
        def keep(entry):
            path, state = entry
            if path is None:
                return paths.isdisjoint(state)
            return selection_only or path not in paths

        self._undo_stack = [entry for entry in self._undo_stack if keep(entry)]
        self._redo_stack = [entry for entry in self._redo_stack if keep(entry)]

    def _undo_edit(self):
        self._restore_edit(self._undo_stack, self._redo_stack)

    def _redo_edit(self):
        self._restore_edit(self._redo_stack, self._undo_stack)

    def _restore_edit(self, source, destination):
        if not source:
            return
        path, wings = source.pop()
        if path is None:
            previous = self._apply_wing_selection(wings)
            if previous:
                destination.append((None, previous))
            return
        image = self.images.get(path)
        if image is None:
            return
        destination.append((path, image.wings))
        image.wings = wings
        image.is_modified = True
        image.analyze_all_wings()
        self._auto_save_tps(image)
        self._refresh_file_list_labels()
        if image is self.current_image:
            self._update_display()
        if image is self.current_image or self.single_wing_mode:
            self._update_analysis_widget()
            self._update_interpretation_widgets()
        self._update_batch_widget()

    def _sync_wing_points_19(self, wing, *, is_manual: bool):
        if len(getattr(wing, "points_19", ())) == 19:
            for index, point in zip(landmarks19.WINGSDIG8_IN_19PT, wing.points):
                extended = wing.points_19[index]
                extended.x, extended.y, extended.is_manual = point.x, point.y, is_manual

    def _manual_point_coordinates(self, x: float, y: float):
        if self.current_image.landmark_mode == 19:
            return x, y
        return (float(round(x)) if math.isfinite(x) else x,
                float(round(y)) if math.isfinite(y) else y)

    def _on_point_moved(self, wing_idx: int, point_idx: int, x: float, y: float):
        """Перемещение точки (сохраняет эталонные точки points_gt нетронутыми!)"""
        if not self.current_image:
            return

        if 0 <= wing_idx < len(self.current_image.wings):
            wing = self.current_image.wings[wing_idx]
            if 0 <= point_idx < len(wing.points):
                self._remember_edit()
                # Если крыло было из TPS ('gt'), а points_gt ещё не скопирован - сохраняем копию эталона
                if not getattr(wing, 'points_gt', None) and any(s == 'gt' for s in wing.point_sources):
                    wing.points_gt = [WingPoint(p.x, p.y, p.is_manual) for p in wing.points]

                point = wing.points[point_idx]
                point.x, point.y = self._manual_point_coordinates(x, y)
                point.is_manual = True
                self._sync_wing_points_19(wing, is_manual=True)
                if point_idx < len(wing.point_sources):
                    wing.point_sources[point_idx] = 'manual'
                if point_idx in wing.template_points_pending and math.isfinite(x) and math.isfinite(y):
                    wing.template_points_pending.remove(point_idx)
                self.current_image.is_modified = True

                self.current_image.analyze_all_wings()
                self._auto_save_tps(self.current_image)
                self._update_display()
                self._update_analysis_widget()
                self._update_interpretation_widgets()
                self._update_wings_table()
                self._update_batch_widget()
                self.wing_guide.set_active_point(point_idx)

    def _can_add_classic_wing(self) -> bool:
        if getattr(self.current_image, "landmark_mode", 8) == 19:
            self.statusBar().showMessage("В режиме 19 точек нельзя добавлять 8-точечные крылья.", 8000)
            return False
        return True

    def _on_bbox_created(self, x1, y1, x2, y2):
        """Создание рамки: если загружена model_pose, автоматически распознаёт 8 точек внутри рамки!"""
        if self._recognition_busy() or not self.current_image or not self._can_add_classic_wing():
            return

        self._remember_edit()
        bbox = BBox(x1, y1, x2, y2)
        recognized_wing = None
        if self.model_pose is not None and self.current_image.path.exists():
            recognized_wing = ProcessingWorker.recognize_wing_in_bbox(
                self.current_image.path,
                bbox,
                self.model_pose,
                self.device,
                model_stage2=self.model_stage2,
                model_subpixel=self.model_subpixel,
                model_stage2_portable=self.model_stage2_portable,
                local_refinement=self.local_refinement,
            )

        if recognized_wing is not None:
            wing = recognized_wing
            if hasattr(wing, "apply_p4_style"):
                wing.apply_p4_style(getattr(self, "p4_style", P4_STYLE_BALANCED))
            self.statusBar().showMessage("✅ Крыло в рамке автоматически распознано (8 точек)!")
        else:
            # Создаём 8 точек внутри рамки по анатомическому шаблону, чтобы их было видно и удобно поправить мышкой
            w_box = max(20.0, x2 - x1)
            h_box = max(20.0, y2 - y1)
            from .wing_guide_widget import WingSchematicCanvas
            pts = [
                WingPoint(x=float(round(x1 + nx * w_box)), y=float(round(y1 + ny * h_box)), is_manual=True)
                for nx, ny in WingSchematicCanvas.NORM_POINTS
            ]
            wing = Wing(
                points=pts, bbox=bbox, point_sources=["manual"] * NUM_POINTS,
                template_points_pending=list(range(NUM_POINTS)),
            )
            self.statusBar().showMessage("Шаблон: поставьте все 8 точек на пересечения жилок для расчёта.")

        self.current_image.wings.append(wing)
        self.current_image.is_modified = True
        self.current_image.analyze_all_wings()
        self._auto_save_tps(self.current_image)
        self.chk_bbox.setChecked(True)
        self._update_display()
        self._refresh_file_list_labels()
        self._update_analysis_widget()
        self._update_interpretation_widgets()
        self._update_batch_widget()

    def _on_bbox_changed(self, wing_idx, x1, y1, x2, y2):
        """Изменение размера/положения рамки"""
        if self._recognition_busy() or not self.current_image:
            return

        if 0 <= wing_idx < len(self.current_image.wings):
            self._remember_edit()
            wing = self.current_image.wings[wing_idx]
            wing.bbox = BBox(x1, y1, x2, y2)
            # Если у крыла не было валидных точек или загружена model_pose - распознаём по новой рамке
            if self.model_pose is not None and self.current_image.path.exists():
                rec = ProcessingWorker.recognize_wing_in_bbox(
                    self.current_image.path,
                    wing.bbox,
                    self.model_pose,
                    self.device,
                    model_stage2=self.model_stage2,
                    model_subpixel=self.model_subpixel,
                    model_stage2_portable=self.model_stage2_portable,
                    local_refinement=self.local_refinement,
                )
                if rec is not None:
                    if hasattr(rec, "apply_p4_style"):
                        rec.apply_p4_style(getattr(self, "p4_style", P4_STYLE_BALANCED))
                    wing.points = rec.points
                    wing.points_yolo = rec.points_yolo
                    if isinstance(getattr(rec, "points_stage1", None), list):
                        wing.points_stage1 = list(rec.points_stage1)
                    if isinstance(getattr(rec, "points_stage2", None), list):
                        wing.points_stage2 = list(rec.points_stage2)
                    wing.point_sources = rec.point_sources
                    wing.template_points_pending.clear()
                    wing.p4_balanced_anchor = getattr(rec, "p4_balanced_anchor", None)
                    wing.p4_style_applied = getattr(rec, "p4_style_applied", P4_STYLE_BALANCED)
        else:
            return

        self.current_image.is_modified = True
        self.current_image.analyze_all_wings()
        self._auto_save_tps(self.current_image)
        self._update_display()
        self._update_analysis_widget()
        self._update_interpretation_widgets()
        self._update_batch_widget()

    def _on_bbox_recognize_requested(self, wing_idx: int):
        """Распознать точки внутри выбранной рамки по команде контекстного меню"""
        if self._recognition_busy() or not self.current_image or not (0 <= wing_idx < len(self.current_image.wings)):
            return
        wing = self.current_image.wings[wing_idx]
        if not wing.bbox:
            return
        if self.model_pose is None:
            QMessageBox.information(self, "Распознавание в рамке", "Модель распознавания точек не загружена.")
            return
        rec = ProcessingWorker.recognize_wing_in_bbox(
            self.current_image.path,
            wing.bbox,
            self.model_pose,
            self.device,
            model_stage2=self.model_stage2,
            model_subpixel=self.model_subpixel,
            model_stage2_portable=self.model_stage2_portable,
            local_refinement=self.local_refinement,
        )
        if rec is not None:
            self._remember_edit()
            if hasattr(rec, "apply_p4_style"):
                rec.apply_p4_style(getattr(self, "p4_style", P4_STYLE_BALANCED))
            wing.points = rec.points
            wing.points_yolo = rec.points_yolo
            if isinstance(getattr(rec, "points_stage1", None), list):
                wing.points_stage1 = list(rec.points_stage1)
            if isinstance(getattr(rec, "points_stage2", None), list):
                wing.points_stage2 = list(rec.points_stage2)
            wing.point_sources = rec.point_sources
            wing.template_points_pending.clear()
            wing.p4_balanced_anchor = getattr(rec, "p4_balanced_anchor", None)
            wing.p4_style_applied = getattr(rec, "p4_style_applied", P4_STYLE_BALANCED)
            self.current_image.is_modified = True
            self.current_image.analyze_all_wings()
            self._auto_save_tps(self.current_image)
            self._update_display()
            self._update_analysis_widget()
            self._update_interpretation_widgets()
            self._update_batch_widget()
            self.statusBar().showMessage(f"✅ Точки крыла №{wing_idx + 1} распознаны внутри рамки.")
        else:
            QMessageBox.warning(
                self,
                "Распознавание в рамке",
                "Не удалось автоматически найти 8 точек в этой рамке. Подвиньте точки мышкой вручную."
            )

    def _reset_selected_wing(self):
        row = self.wings_table.currentRow()
        if row >= 0:
            self._on_wing_reset_requested(row)

    def _on_wing_reset_requested(self, wing_idx: int):
        """Вернуть разметку TPS либо итоговые автоматические точки до правок."""
        if not self.current_image or not (0 <= wing_idx < len(self.current_image.wings)):
            return
        wing = self.current_image.wings[wing_idx]
        self._remember_edit()
        if getattr(wing, 'points_gt', None) and len(wing.points_gt) == 8:
            wing.points = [WingPoint(p.x, p.y, False) for p in wing.points_gt]
            wing.point_sources = ['gt'] * 8
        elif getattr(wing, 'points_stage2', None) and len(wing.points_stage2) == 8:
            wing.points = [WingPoint(p.x, p.y, False) for p in wing.points_stage2]
            wing.point_sources = ['stage2'] * 8
        elif getattr(wing, 'points_yolo', None) and len(wing.points_yolo) == 8:
            wing.points = [WingPoint(p.x, p.y, False) for p in wing.points_yolo]
            wing.point_sources = ['yolo'] * 8
        else:
            self.statusBar().showMessage("У этого крыла нет сохранённых исходных точек для сброса.")
            return

        wing.apply_p4_style(self.p4_style)
        self._sync_wing_points_19(wing, is_manual=False)
        self.current_image.is_modified = True
        self.current_image.analyze_all_wings()
        self._auto_save_tps(self.current_image)
        self._update_display()
        self._update_analysis_widget()
        self._update_interpretation_widgets()
        self._update_batch_widget()
        self.statusBar().showMessage(f"🔄 Точки крыла №{wing_idx + 1} возвращены к исходным.")

    def _on_point_delete(self, wing_idx, point_idx):
        """Удаление точки (включая временную точку режима ADD) или крыла"""
        if self._recognition_busy() or not self.current_image:
            return
        if wing_idx == len(self.current_image.wings) and self.adding_points:
            if point_idx < 0:
                self._cancel_adding()
                self.wing_guide.set_active_point(0 if self.edit_mode == EditMode.ADD else None)
                self._update_status_bar()
                return
            if 0 <= point_idx < len(self.adding_points):
                self.adding_points.pop(point_idx)
                if point_idx < len(self.temp_add_items):
                    removed_item = self.temp_add_items.pop(point_idx)
                    try:
                        self.scene.removeItem(removed_item)
                    except Exception:
                        pass
                base_wing_idx = len(self.current_image.wings)
                for i, t_item in enumerate(self.temp_add_items):
                    g_idx = base_wing_idx * NUM_POINTS + i
                    if hasattr(t_item, "update_indices"):
                        t_item.update_indices(base_wing_idx, i, g_idx)
                    else:
                        t_item.wing_idx = base_wing_idx
                        t_item.point_idx = i
                        t_item.global_idx = g_idx
                self.wing_guide.set_active_point(len(self.adding_points))
                self._update_status_bar()
            return
        if wing_idx < 0 or wing_idx >= len(self.current_image.wings):
            return

        wing = self.current_image.wings[wing_idx]

        if point_idx >= 0:
            reply = QMessageBox.question(
                self,
                "Удаление точки",
                f"Удалить точку №{point_idx + 1} с крыла №{wing_idx + 1}?\n\n"
                f"Подсказка: чтобы поставить её заново, выберите инструмент «➕ Поставить точки» и кликните в нужное место крыла "
                f"(или нажмите «🔄 Сбросить точки»).",
                QMessageBox.Yes | QMessageBox.No
            )
            if reply == QMessageBox.Yes:
                self._remember_edit()
                while len(wing.point_sources) < NUM_POINTS:
                    wing.point_sources.append('final')
                if not getattr(wing, 'points_gt', None) and any(s == 'gt' for s in wing.point_sources):
                    wing.points_gt = [WingPoint(p.x, p.y, p.is_manual) for p in wing.points]
                if 0 <= point_idx < len(wing.points):
                    wing.points[point_idx].x = float("nan")
                    wing.points[point_idx].y = float("nan")
                    wing.points[point_idx].is_manual = True
                if 0 <= point_idx < len(wing.point_sources):
                    wing.point_sources[point_idx] = 'manual'
                self.current_image.is_modified = True
                self.current_image.analyze_all_wings()
                self._update_display()
                self._update_analysis_widget()
                self._update_interpretation_widgets()
                self._update_batch_widget()
        else:
            reply = QMessageBox.question(
                self, "Удаление", f"Удалить крыло №{wing_idx + 1}?",
                QMessageBox.Yes | QMessageBox.No
            )
            if reply == QMessageBox.Yes:
                self._remember_edit()
                self._cancel_adding()
                del self.current_image.wings[wing_idx]
                self.selected_wing_idx = -1
                self.current_image.is_modified = True
                self.current_image.analyze_all_wings()
                self._auto_save_tps(self.current_image)
                self._update_display()
                self._refresh_file_list_labels()
                if not self.current_image.wings:
                    self.wing_guide.set_active_point(None)
                self._update_analysis_widget()
                self._update_interpretation_widgets()
                self._update_batch_widget()

    def _on_bbox_delete(self, wing_idx):
        """Удаление рамки"""
        self._on_point_delete(wing_idx, -1)

    def _delete_selected_wing(self):
        """Удалить выбранное крыло (или выделенную область Ножниц в режиме SPLIT)."""
        if self._recognition_busy():
            return
        focus_w = QApplication.focusWidget()
        if isinstance(focus_w, (QSpinBox, QLineEdit, QTextEdit, QComboBox)):
            return
        if self.edit_mode == EditMode.SPLIT:
            for item in list(self.split_region_items):
                try:
                    if item.isSelected():
                        self._on_split_region_delete(item.region_idx)
                        return
                except RuntimeError:
                    pass
        row = self.wings_table.currentRow()
        if row < 0 and self.current_image and 0 <= self.selected_wing_idx < len(self.current_image.wings):
            row = self.selected_wing_idx
        if row < 0:
            self.statusBar().showMessage("Сначала выберите крыло в таблице справа или кликните по его точке на скане")
            return
        self._on_point_delete(row, -1)

    def _on_scene_clicked(self, x: float, y: float):
        """Клик по сцене в режиме ADD: сначала дозаполняет пропущенную точку (NaN), иначе создаёт новое крыло из 8 точек"""
        if self.edit_mode != EditMode.ADD or not self.current_image:
            return

        x, y = self._manual_point_coordinates(x, y)

        # Проверяем, есть ли у крыльев удалённая точка (NaN), которую пользователь хочет поставить заново
        if not self.adding_points:
            for w_idx, wing in enumerate(self.current_image.wings):
                active = wing.get_active_points()
                for p_idx, (px, py) in enumerate(active):
                    if not (math.isfinite(px) and math.isfinite(py)):
                        self._remember_edit()
                        while len(wing.points) < NUM_POINTS:
                            wing.points.append(WingPoint(0.0, 0.0, True))
                        wing.points[p_idx].x = x
                        wing.points[p_idx].y = y
                        wing.points[p_idx].is_manual = True
                        self._sync_wing_points_19(wing, is_manual=True)
                        if p_idx < len(wing.point_sources):
                            wing.point_sources[p_idx] = 'manual'
                        if p_idx in wing.template_points_pending:
                            wing.template_points_pending.remove(p_idx)
                        self.current_image.is_modified = True
                        self.current_image.analyze_all_wings()
                        self._auto_save_tps(self.current_image)
                        self._update_display()
                        self._update_analysis_widget()
                        self._update_interpretation_widgets()
                        self._update_batch_widget()
                        self.statusBar().showMessage(
                            f"📍 Точка №{p_idx + 1} на крыле №{w_idx + 1} восстановлена!"
                        )
                        return

        if not self._can_add_classic_wing():
            return
        self.adding_points.append((x, y))
        cur_pt_idx = len(self.adding_points) - 1

        global_idx = len(self.current_image.wings) * NUM_POINTS + cur_pt_idx
        pt_item = PointItem(
            x, y, global_idx, len(self.current_image.wings), cur_pt_idx,
            radius=self.point_radius, color=QColor(255, 165, 0),
            source_type='temp_add',
        )
        pt_item.setZValue(210)
        self.scene.addItem(pt_item)
        self.temp_add_items.append(pt_item)

        self.statusBar().showMessage(f"Поставлена точка {len(self.adding_points)} из 8")
        if len(self.adding_points) < NUM_POINTS:
            self.wing_guide.set_active_point(len(self.adding_points))

        if len(self.adding_points) == NUM_POINTS:
            self._remember_edit()
            wing = Wing(
                points=[WingPoint(x=pt[0], y=pt[1], is_manual=True) for pt in self.adding_points],
                point_sources=['manual'] * 8,
                is_mirrored=self.current_image.is_mirrored,
            )
            wing.analyze(
                image_height=self.current_image.height if self.current_image.height > 0 else None,
                image_width=self.current_image.width if self.current_image.width > 0 else None,
                image_dpi=self.current_image.dpi,
            )
            self.current_image.wings.append(wing)
            self.current_image.is_modified = True
            self._auto_save_tps(self.current_image)
            self._cancel_adding()
            self._update_display()
            self._refresh_file_list_labels()
            self._update_analysis_widget()
            self._update_interpretation_widgets()
            self._update_batch_widget()
            self.wing_guide.set_active_point(0)
            self.statusBar().showMessage("✅ Новое крыло из 8 точек добавлено!")

    def _cancel_adding(self):
        """Отмена добавления"""
        self.adding_points.clear()
        for item in self.temp_add_items:
            try:
                if item.scene() is self.scene:
                    self.scene.removeItem(item)
            except RuntimeError:
                pass
        self.temp_add_items.clear()

    def _cancel_action(self):
        """Отмена действия (в режиме ADD удаляет последнюю поставленную точку по одному шагу)"""
        if self.edit_mode == EditMode.ADD and self.adding_points:
            self.adding_points.pop()
            if self.temp_add_items:
                last_item = self.temp_add_items.pop()
                self.scene.removeItem(last_item)
            self.wing_guide.set_active_point(len(self.adding_points))
            self.statusBar().showMessage(f"Точек: {len(self.adding_points)}/8")
        else:
            self._set_edit_mode(EditMode.VIEW)

    def _process_smart(self):
        """Умная обработка"""
        selected_paths = []
        for i in range(self.file_list.count()):
            item = self.file_list.item(i)
            if item.checkState() == Qt.Checked:
                selected_paths.append(Path(item.data(Qt.UserRole)))

        if selected_paths:
            self._process_images(selected_paths)
        elif self.current_image:
            self._process_images([self.current_image.path])
        else:
            self.statusBar().showMessage("Сначала откройте скан или папку с крыльями")

    @staticmethod
    def _recognition_state(image):
        """Различать повторный расчёт и правки во время работы нейросети."""
        return tuple(
            (tuple(wing.get_active_points()), tuple(wing.point_sources), wing.is_enabled,
             copy.copy(wing.bbox), tuple(wing.template_points_pending),
             tuple((p.x, p.y, p.is_manual) for p in wing.points_19))
            for wing in image.wings
        )

    def _recognition_busy(self) -> bool:
        return self._recognition_pending or (self.worker is not None and self.worker.isRunning())

    def _set_recognition_busy(self, busy: bool):
        self._recognition_pending = busy
        for control in (self.btn_reprocess_fresh, self.btn_reload_tps, self.act_reprocess_fresh, self.act_process):
            control.setEnabled(not busy)
        self.btn_reprocess_fresh.setText("Распознаю..." if busy else "🔄 Распознать с нуля (нейросеть)")
        self.progress_bar.setVisible(busy)
        if busy:
            self.progress_bar.setRange(0, 0)
            self.statusBar().showMessage("Распознаю крылья. Прежние точки видны до окончания расчёта.")

    def _process_images(self, paths, force: bool = False):
        """Обработать изображения"""
        if self._recognition_busy() or self._closing:
            self.statusBar().showMessage('Обработка уже выполняется')
            return
        if getattr(self, 'split_worker', None) and self.split_worker.isRunning():
            self.statusBar().showMessage('Дождитесь завершения нарезки скана (Ножницы)')
            return
        paths = [Path(p) for p in paths if not _coordinates_only(Path(p))]
        if not paths:
            self.statusBar().showMessage("Для распознавания нужен скан крыльев")
            return
        if not self.model_det or not self.model_pose:
            QMessageBox.critical(
                self,
                "Модели не найдены",
                "Нейросетевые модели распознавания крыльев не загружены.\n"
                "Убедитесь, что файлы весов находятся в папке models/."
            )
            return

        images = [self.images[str(p)] for p in paths if str(p) in self.images]
        if any(not self._check_scan_version(image) for image in images):
            return
        states = {str(image.path): self._recognition_state(image) for image in images}
        if force:
            for image in images:
                # Несохранённый автоматический результат можно посчитать заново.
                # Закрытие, возврат к TPS и ручные изменения по-прежнему защищены.
                if (image.is_modified and states[str(image.path)] != getattr(image, "_unsaved_auto_state", None)
                        and not self._confirm_replacing_edits(image, "Распознать с нуля")):
                    return
        elif any(image.wings or image.is_modified for image in images):
            warning = " Несохранённые изменения будут потеряны." if any(i.is_modified for i in images) else ""
            if QMessageBox.question(
                self, "Повторная обработка",
                f"Заменить имеющиеся точки новым распознаванием?{warning}\n\n"
                "Фото не изменятся. Защищённые файлы .tps останутся на диске без изменений.",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            ) != QMessageBox.Yes:
                return

        self.worker = ProcessingWorker(
            paths, self.model_det, self.model_pose,
            self.model_stage2, self.device,
            model_subpixel=self.model_subpixel,
            model_stage2_portable=self.model_stage2_portable,
            local_refinement=self.local_refinement,
            compute_profile=self.compute_profile,
        )
        self.worker.progress.connect(self._on_recognition_progress)
        self.worker.fresh_recognition = force
        self.worker.recognition_states = states
        self.worker.finished.connect(self._on_finished)
        self.worker.error.connect(self._on_error)
        self._set_recognition_busy(True)
        try:
            self.worker.start()
        except RuntimeError as exc:
            self._on_error(str(exc))

    def _on_recognition_progress(self, current, total, message):
        if getattr(self, "_closing", False):
            return
        if isinstance(self.sender(), QThread) and self.sender() is not self.worker:
            return
        # Сигнал приходит до чтения снимка. Текущий файл ещё не обработан.
        if total > 1:
            self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(max(0, current - 1))
        self.statusBar().showMessage(f"Распознаю {current} из {total}. {message}")

    def _on_progress(self, current, total, message):
        if self._closing:
            return
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(current)
        self.statusBar().showMessage(message)

    def _on_finished(self, results):
        """Завершение обработки (с быстрым чтением размеров через image_size и подсказкой при 0 крыльев)"""
        if getattr(self, "_closing", False):
            return
        worker = self.sender()
        if self._applying_recognition_results or (isinstance(worker, QThread) and worker is not self.worker):
            return
        self._applying_recognition_results = True
        try:
            self._apply_recognition_results(results, worker)
        finally:
            self._applying_recognition_results = False
            error = self._deferred_recognition_error
            self._deferred_recognition_error = None
            if error is not None:
                self._on_error(error)
            elif not self._closing:
                self._set_recognition_busy(False)

    def _apply_recognition_results(self, results, worker):
        zero_wing_files = []
        kept = 0
        recovered = 0
        unsaved = 0
        changed_scans = 0
        fresh = getattr(worker, "fresh_recognition", False)
        states = getattr(worker, "recognition_states", {})

        for path_str, wings in results.items():
            if path_str in self.images:
                img_data = self.images[path_str]
                if not wings:
                    zero_wing_files.append(img_data.path.name)
                    if img_data.wings or img_data.is_modified:
                        kept += 1
                    else:
                        img_data.is_processed = True
                    continue
                if not self._check_scan_version(img_data):
                    kept += 1
                    changed_scans += 1
                    continue
                changed = path_str in states and self._recognition_state(img_data) != states[path_str]
                if (changed or path_str not in states) and not self._confirm_replacing_edits(
                    img_data, "Результат распознавания", changed_during_run=changed,
                ):
                    kept += 1
                    continue
                if self._closing:
                    return
                self._discard_edit_history({path_str})
                existing_tps = self._find_tps_for_image(img_data.path)
                img_data.ignore_external_tps = img_data.is_external_tps or (
                    existing_tps is not None and (fresh or img_data.ignore_external_tps)
                )
                img_data.tps_load_warning = ""
                img_data.measurement_source = None
                img_data.source_format = ""
                img_data._aek_imported = False
                if getattr(wings[0], "recovery_method", ""):
                    recovered += 1
                img_data.is_mirrored = bool(getattr(wings[0], "is_mirrored", False))
                img_data.rounding_offsets = None
                img_data.wings = _sort_recognized_wings(wings)
                if img_data is self.current_image and not 0 <= self.selected_wing_idx < len(img_data.wings):
                    self.selected_wing_idx = -1
                if not all(len(getattr(w, "points_19", ())) == 19 for w in img_data.wings):
                    img_data.landmark_mode = 8
                    img_data.tps19_format = None
                    img_data.tps_decimal_sep = ","
                if hasattr(img_data, "apply_p4_style_all_wings"):
                    for w in img_data.wings:
                        if hasattr(w, "apply_p4_style"):
                            w.apply_p4_style(getattr(self, "p4_style", P4_STYLE_BALANCED))
                img_data.is_modified = True
                img_data.analysis_results = {}
                img_data.is_processed = True

                if img_data.height == 0:
                    try:
                        w, h = image_size(img_data.path)
                        img_data.width = w
                        img_data.height = h
                    except Exception:
                        pixmap = read_pixmap(img_data.path)
                        img_data.width = pixmap.width()
                        img_data.height = pixmap.height()

                img_data.analyze_all_wings()
                img_data._unsaved_auto_state = None
                if not self._auto_save_tps(img_data):
                    unsaved += 1
                    if img_data.ignore_external_tps:
                        img_data._unsaved_auto_state = self._recognition_state(img_data)

        self._refresh_file_list_labels()
        self._update_tps_source_banner()
        self._update_display()
        self._update_analysis_widget()
        self._update_interpretation_widgets()
        self._update_batch_widget()

        message = f"✅ Обработка завершена (файлов: {len(results)})"
        if kept:
            message += f". Оставлена прежняя разметка у файлов: {kept}."
        if changed_scans:
            message += f" Изменившиеся сканы нужно открыть заново ({changed_scans})."
        if unsaved:
            message += f" Новые точки пока только в окне ({unsaved}). Для записи в .tps нажмите «Сохранить»."
        if recovered:
            message += f" Снимков с повторным поиском (↻): {recovered}. Проверьте точки 1 и 4."
        self.statusBar().showMessage(message)

        if zero_wing_files and len(results) == 1:
            QMessageBox.information(
                self,
                "Крылья не распознаны автоматически",
                f"На изображении «{zero_wing_files[0]}» нейросеть не смогла автоматически выделить крылья.\n\n"
                "Возможные причины:\n"
                "• Слишком размытое, тёмное или бликующее фото (рекомендуется скан на светлом фоне от 1200 DPI);\n"
                "• Крылья соприкасаются друг с другом или обрезаны краем кадра.\n\n"
                "💡 Что делать:\n"
                "• Если крылья на скане расположены вертикально или вверх ногами - нажмите «↺ -90°», «↻ 90°» или «🔄 180°» на верхней панели;\n"
                "• Если на одном листе отсканировано сразу 5-10 семей - нажмите «✂ Ножницы» рядом с кнопками поворота, чтобы разрезать лист на отдельные файлы семей;\n"
                "• Или нажмите кнопку «⬜ Рамка» на верхней панели и обведите крыло прямоугольником - "
                "программа расставит внутри него 8 точек!"
            )

    def _on_error(self, msg):
        if getattr(self, "_closing", False):
            return
        if isinstance(self.sender(), QThread) and self.sender() is not self.worker:
            return
        if self._applying_recognition_results:
            # Диалог подтверждения может принять error сразу вслед за finished.
            self._deferred_recognition_error = msg
            return
        try:
            self.statusBar().showMessage("Произошла ошибка распознавания. Проверьте результаты перед сохранением.")
            QMessageBox.critical(self, "Ошибка", msg)
        finally:
            self._set_recognition_busy(False)

    def _toggle_left_panel(self):
        if not hasattr(self, "left_panel"):
            return
        sizes = self.main_splitter.sizes()
        total = sum(sizes) or (self._saved_left_size + 900 + self._saved_right_size)
        right_width = 0 if self.right_collapsed else (sizes[2] if len(sizes) > 2 and sizes[2] > 0 else self._saved_right_size)

        if not self.left_collapsed:
            if len(sizes) > 0 and sizes[0] > 0:
                self._saved_left_size = sizes[0]
            center_width = total - right_width
            self.main_splitter.setSizes([0, center_width, right_width])
            self.left_panel.setVisible(False)
            self.left_collapsed = True
        else:
            center_width = max(0, total - self._saved_left_size - right_width)
            self.main_splitter.setSizes([self._saved_left_size, center_width, right_width])
            self.left_panel.setVisible(True)
            self.left_collapsed = False

    def _toggle_right_panel(self):
        sizes = self.main_splitter.sizes()
        total = sum(sizes) or (self._saved_left_size + 900 + self._saved_right_size)
        left_width = 0 if self.left_collapsed else (sizes[0] if len(sizes) > 0 and sizes[0] > 0 else self._saved_left_size)

        if not self.right_collapsed:
            if len(sizes) > 2 and sizes[2] > 0:
                self._saved_right_size = sizes[2]
            center_width = total - left_width
            self.main_splitter.setSizes([left_width, center_width, 0])
            self.right_panel.setVisible(False)
            self.right_collapsed = True
        else:
            center_width = max(0, total - left_width - self._saved_right_size)
            self.main_splitter.setSizes([left_width, center_width, self._saved_right_size])
            self.right_panel.setVisible(True)
            self.right_collapsed = False

    def _toggle_minimap(self):
        """Показать/скрыть миникарту навигации."""
        self.view.toggle_minimap()

    def _toggle_single_wing_mode(self, checked):
        """Включение/выключение режима объединения нескольких файлов в 1 семью."""
        if self.single_wing_mode != bool(checked):
            self._merged_paths_key = None
        self.single_wing_mode = bool(checked)
        if hasattr(self, "chk_single_wing") and self.chk_single_wing.isChecked() != self.single_wing_mode:
            self.chk_single_wing.blockSignals(True)
            try:
                self.chk_single_wing.setChecked(self.single_wing_mode)
            finally:
                self.chk_single_wing.blockSignals(False)
        self._last_checked_paths = tuple(self._get_checked_file_paths())
        if not self.single_wing_mode:
            self._merged_colony_custom_name = ""
            self._merged_colony_sources_key = ()
            self._restore_sample_modes()
        self._update_analysis_widget()
        self._update_interpretation_widgets()
        self._update_batch_widget()

    @property
    def _gpt_client(self):
        return self.gpt_client

    @_gpt_client.setter
    def _gpt_client(self, value):
        self.gpt_client = value

    @property
    def _gpt_model(self):
        return self.gpt_model

    @_gpt_model.setter
    def _gpt_model(self, value):
        self.gpt_model = value

    @property
    def _gpt_enabled(self):
        return self.gpt_enabled

    @_gpt_enabled.setter
    def _gpt_enabled(self, value):
        self.gpt_enabled = bool(value)

    @property
    def _gpt_api_key(self):
        return self.gpt_api_key

    @_gpt_api_key.setter
    def _gpt_api_key(self, value):
        self.gpt_api_key = value

    @staticmethod
    def _resolve_ai_effective(user_cfg: Optional[dict], user_key: str) -> dict:
        resolver = _get_resolve_ai_config_fn()
        if resolver is not None:
            return resolver(user_cfg, user_key)
        cfg = dict(user_cfg) if isinstance(user_cfg, dict) else {}
        key = str(user_key or "").strip()
        base_url = str(cfg.get("base_url") or DEFAULT_AI_BASE_URL).strip() or DEFAULT_AI_BASE_URL
        primary = str(cfg.get("model") or DEFAULT_AI_PRIMARY_MODEL).strip() or DEFAULT_AI_PRIMARY_MODEL
        fallback = str(cfg.get("fallback_model") or DEFAULT_AI_FALLBACK_MODEL).strip() or DEFAULT_AI_FALLBACK_MODEL
        enabled = bool(cfg.get("enabled", False) and key)
        auto_enabled = bool(cfg.get("auto_enabled", False) and enabled)
        return {
            "api_key": key,
            "base_url": base_url,
            "primary_model": primary,
            "fallback_model": fallback,
            "enabled": enabled,
            "auto_enabled": auto_enabled,
            "key_source": "custom" if key else "none",
            "has_embedded_key": False,
            "masked_key": "",
        }

    def _load_gpt_config(self):
        self._gpt_config_path = Path.home() / ".neuroWingHybrid_gpt.json"
        user_cfg: dict = {}
        if self._gpt_config_path.exists():
            try:
                parsed = json.loads(self._gpt_config_path.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    user_cfg = parsed
            except Exception:
                user_cfg = {}

        user_key = ""
        try:
            from ..core.credential_store import read_key
            user_key = str(read_key() or "").strip()
        except Exception:
            user_key = ""
        if not user_key:
            user_key = str(user_cfg.get("api_key") or "").strip()

        eff = self._resolve_ai_effective(user_cfg, user_key)
        self.gpt_api_key = str(eff.get("api_key") or "").strip()
        self.gpt_base_url = str(eff.get("base_url") or DEFAULT_AI_BASE_URL).strip() or DEFAULT_AI_BASE_URL
        self.gpt_model = str(eff.get("primary_model") or DEFAULT_AI_PRIMARY_MODEL).strip() or DEFAULT_AI_PRIMARY_MODEL
        self.gpt_fallback_model = str(eff.get("fallback_model") or DEFAULT_AI_FALLBACK_MODEL).strip() or DEFAULT_AI_FALLBACK_MODEL
        self.gpt_enabled = bool(eff.get("enabled", False))
        self.gpt_auto_enabled = bool(eff.get("auto_enabled", False))
        self.gpt_key_source = str(eff.get("key_source") or "none")
        self.gpt_has_embedded_key = bool(eff.get("has_embedded_key", False))
        self._gpt_custom_key = user_key

        self._init_gpt_client()
        self._apply_gpt_to_widgets()

    def _save_gpt_config(self):
        self._gpt_config_path = getattr(self, "_gpt_config_path", None) or (
            Path.home() / ".neuroWingHybrid_gpt.json"
        )
        custom_key = str(getattr(self, "_gpt_custom_key", "") or "").strip()
        # НИКОГДА не записываем встроенный ключ в keyring или JSON!
        if self.gpt_key_source == "embedded":
            custom_key = ""
        try:
            from ..core.credential_store import write_key
            write_key(custom_key)
        except Exception:
            if custom_key:
                raise

        cfg = {
            "base_url": self.gpt_base_url or DEFAULT_AI_BASE_URL,
            "model": self.gpt_model or DEFAULT_AI_PRIMARY_MODEL,
            "fallback_model": self.gpt_fallback_model or DEFAULT_AI_FALLBACK_MODEL,
            "enabled": bool(self.gpt_enabled),
            "auto_enabled": bool(self.gpt_auto_enabled),
            "ai_v2_configured": True,
        }
        try:
            self._gpt_config_path.write_text(
                json.dumps(cfg, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as e:
            print(f"Не удалось сохранить настройки ИИ: {e}")

    def _init_gpt_client(self):
        self.gpt_client = None
        if not (self.gpt_enabled and self.gpt_api_key):
            return
        try:
            from openai import OpenAI
            kwargs = {
                "api_key": self.gpt_api_key,
                "timeout": 25.0,
                "max_retries": 0,
            }
            if self.gpt_base_url:
                kwargs["base_url"] = self.gpt_base_url
            self.gpt_client = OpenAI(**kwargs)
        except ImportError:
            # Если пакет openai недоступен, ai_interpreter продолжает работать напрямую через urllib.
            self.gpt_client = None
        except Exception:
            # Прямой HTTP-режим в ai_interpreter работает автономно без SDK openai.
            self.gpt_client = None

    def _show_gpt_settings(self):
        from PyQt5.QtWidgets import QFormLayout

        dlg = QDialog(self)
        dlg.setWindowTitle("🤖 ИИ-расшифровка (настройки)")
        dlg.setMinimumWidth(620)

        root_layout = QVBoxLayout(dlg)
        root_layout.setSpacing(10)

        # 1. Понятная статусная плашка сверху
        status_lbl = QLabel()
        status_lbl.setWordWrap(True)

        def _update_status_banner(source: str):
            if source == "embedded":
                status_lbl.setText(
                    "✅ Подключён встроенный ключ НейроКрылья - ИИ-расшифровка работает автоматически "
                    "при наличии интернета (ключ вводить не нужно)."
                )
                status_lbl.setStyleSheet(
                    "background-color: #ebfbee; color: #2b8a3e; border: 1px solid #b2f2bb; "
                    "border-radius: 6px; padding: 8px 10px; font-weight: 500;"
                )
            elif source == "custom":
                status_lbl.setText("🔑 Используется ваш собственный API-ключ.")
                status_lbl.setStyleSheet(
                    "background-color: #e7f5ff; color: #1864ab; border: 1px solid #a5d8ff; "
                    "border-radius: 6px; padding: 8px 10px; font-weight: 500;"
                )
            else:
                status_lbl.setText(
                    "⚪ Встроенный ключ недоступен - введите API-ключ, чтобы включить ИИ-расшифровку."
                )
                status_lbl.setStyleSheet(
                    "background-color: #f8f9fa; color: #495057; border: 1px solid #dee2e6; "
                    "border-radius: 6px; padding: 8px 10px;"
                )

        _update_status_banner(self.gpt_key_source)
        root_layout.addWidget(status_lbl)

        # 2. Основные переключатели
        enabled_chk = QCheckBox("Включить ИИ-расшифровку результатов")
        enabled_chk.setChecked(bool(self.gpt_enabled))
        root_layout.addWidget(enabled_chk)

        auto_chk = QCheckBox("Автоматически делать ИИ-расшифровку при наличии интернета")
        auto_chk.setChecked(bool(self.gpt_auto_enabled))
        auto_chk.setEnabled(enabled_chk.isChecked())
        enabled_chk.toggled.connect(auto_chk.setEnabled)
        root_layout.addWidget(auto_chk)

        # 3. Модели ИИ
        models_form = QFormLayout()
        models_form.setSpacing(8)

        model_edit = QLineEdit(self.gpt_model or DEFAULT_AI_PRIMARY_MODEL)
        model_edit.setPlaceholderText(DEFAULT_AI_PRIMARY_MODEL)
        models_form.addRow("Основная модель (флагман):", model_edit)

        fallback_edit = QLineEdit(self.gpt_fallback_model or DEFAULT_AI_FALLBACK_MODEL)
        fallback_edit.setPlaceholderText(DEFAULT_AI_FALLBACK_MODEL)
        models_form.addRow("Резервная модель (если флагман недоступен):", fallback_edit)

        root_layout.addLayout(models_form)

        # 4. Блок «Свой ключ и сервер (необязательно)»
        custom_group = QGroupBox("Свой ключ и сервер (необязательно)")
        custom_form = QFormLayout(custom_group)
        custom_form.setSpacing(8)

        # ВАЖНО: никогда не подставляем встроенный ключ в поле ввода!
        initial_custom_key = self._gpt_custom_key if self.gpt_key_source == "custom" else ""
        key_edit = QLineEdit(initial_custom_key)
        key_edit.setEchoMode(QLineEdit.Password)
        key_edit.setPlaceholderText("Оставьте пустым (встроенный ключ НейроКрылья)")
        custom_form.addRow("Свой API-ключ:", key_edit)

        initial_url = (
            self.gpt_base_url
            if (self.gpt_base_url and self.gpt_base_url.rstrip("/") != DEFAULT_AI_BASE_URL.rstrip("/"))
            else ""
        )
        url_edit = QLineEdit(initial_url)
        url_edit.setPlaceholderText(DEFAULT_AI_BASE_URL)
        custom_form.addRow("Адрес сервера API (URL):", url_edit)

        def _on_key_text_changed(text: str):
            if text.strip():
                _update_status_banner("custom")
            elif self.gpt_has_embedded_key:
                _update_status_banner("embedded")
            else:
                _update_status_banner("none")

        key_edit.textChanged.connect(_on_key_text_changed)
        root_layout.addWidget(custom_group)

        # 5. Асинхронная проверка связи с ИИ
        test_row = QHBoxLayout()
        test_btn = QPushButton("🔌 Проверить связь с ИИ")
        test_row.addWidget(test_btn)
        test_row.addStretch()
        root_layout.addLayout(test_row)

        test_status_lbl = QLabel("")
        test_status_lbl.setWordWrap(True)
        test_status_lbl.setVisible(False)
        root_layout.addWidget(test_status_lbl)

        active_test_ref = {"worker": None, "closed": False}

        def _set_test_status(text: str, kind: str = "info"):
            test_status_lbl.setText(text)
            if kind == "ok":
                test_status_lbl.setStyleSheet(
                    "background-color: #ebfbee; color: #2b8a3e; border: 1px solid #b2f2bb; "
                    "border-radius: 6px; padding: 7px 10px; font-weight: 500;"
                )
            elif kind == "error":
                test_status_lbl.setStyleSheet(
                    "background-color: #fff5f5; color: #c92a2a; border: 1px solid #ffc9c9; "
                    "border-radius: 6px; padding: 7px 10px;"
                )
            else:
                test_status_lbl.setStyleSheet(
                    "background-color: #e7f5ff; color: #1864ab; border: 1px solid #a5d8ff; "
                    "border-radius: 6px; padding: 7px 10px;"
                )
            test_status_lbl.setVisible(True)

        def _test_connection():
            prev_w = active_test_ref.get("worker")
            if prev_w is not None and prev_w.isRunning():
                return

            typed_key = key_edit.text().strip()
            typed_url = url_edit.text().strip()
            typed_primary = model_edit.text().strip() or DEFAULT_AI_PRIMARY_MODEL
            typed_fallback = fallback_edit.text().strip() or DEFAULT_AI_FALLBACK_MODEL

            probe_cfg = {
                "base_url": typed_url,
                "model": typed_primary,
                "fallback_model": typed_fallback,
                "enabled": True,
                "auto_enabled": False,
                "ai_v2_configured": True,
            }
            eff = self._resolve_ai_effective(probe_cfg, typed_key)
            effective_key = str(eff.get("api_key") or "").strip()
            if not effective_key:
                _set_test_status(
                    "⚪ Встроенный ключ недоступен - введите свой API-ключ, чтобы проверить связь.",
                    "error",
                )
                return

            test_btn.setEnabled(False)
            test_btn.setText("⏳ Проверяю связь с ИИ...")
            _set_test_status("⏳ Отправляю тестовый запрос (основная + резервная модель)...", "info")

            worker = _AIConnectionTestWorker(
                api_key=effective_key,
                base_url=str(eff.get("base_url") or typed_url or DEFAULT_AI_BASE_URL),
                primary_model=str(eff.get("primary_model") or typed_primary),
                fallback_model=str(eff.get("fallback_model") or typed_fallback),
                parent=self,
            )
            active_test_ref["worker"] = worker
            self._ai_test_workers.append(worker)

            def _on_result(ok: bool, msg: str):
                if active_test_ref["closed"]:
                    return
                test_btn.setEnabled(True)
                test_btn.setText("🔌 Проверить связь с ИИ")
                _set_test_status(msg, "ok" if ok else "error")

            def _on_worker_finished(w=worker):
                if active_test_ref.get("worker") is w:
                    active_test_ref["worker"] = None
                if w in self._ai_test_workers:
                    self._ai_test_workers.remove(w)
                w.deleteLater()

            worker.finished_result.connect(_on_result)
            worker.finished.connect(_on_worker_finished)
            worker.start()

        def _on_dialog_finished(_code: int):
            active_test_ref["closed"] = True
            w = active_test_ref.get("worker")
            if w is not None and w.isRunning():
                w.stop()

        test_btn.clicked.connect(_test_connection)
        dlg.finished.connect(_on_dialog_finished)

        # 6. Кнопки Сохранить / Отмена
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        btn_save = buttons.button(QDialogButtonBox.Save)
        if btn_save is not None:
            btn_save.setText("Сохранить")
        btn_cancel = buttons.button(QDialogButtonBox.Cancel)
        if btn_cancel is not None:
            btn_cancel.setText("Отмена")
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        root_layout.addWidget(buttons)

        if dlg.exec_():
            new_custom_key = key_edit.text().strip()
            new_cfg = {
                "base_url": url_edit.text().strip(),
                "model": model_edit.text().strip() or DEFAULT_AI_PRIMARY_MODEL,
                "fallback_model": fallback_edit.text().strip() or DEFAULT_AI_FALLBACK_MODEL,
                "enabled": enabled_chk.isChecked(),
                "auto_enabled": auto_chk.isChecked(),
                "ai_v2_configured": True,
            }
            eff = self._resolve_ai_effective(new_cfg, new_custom_key)
            self._gpt_custom_key = new_custom_key
            self.gpt_api_key = str(eff.get("api_key") or "").strip()
            self.gpt_base_url = str(eff.get("base_url") or DEFAULT_AI_BASE_URL).strip() or DEFAULT_AI_BASE_URL
            self.gpt_model = str(eff.get("primary_model") or DEFAULT_AI_PRIMARY_MODEL).strip() or DEFAULT_AI_PRIMARY_MODEL
            self.gpt_fallback_model = str(eff.get("fallback_model") or DEFAULT_AI_FALLBACK_MODEL).strip() or DEFAULT_AI_FALLBACK_MODEL
            self.gpt_enabled = bool(eff.get("enabled", False))
            self.gpt_auto_enabled = bool(eff.get("auto_enabled", False))
            self.gpt_key_source = str(eff.get("key_source") or "none")
            self.gpt_has_embedded_key = bool(eff.get("has_embedded_key", False))

            try:
                self._save_gpt_config()
            except Exception as exc:
                safe_err = _sanitize_secret(str(exc), new_custom_key)
                QMessageBox.warning(
                    self,
                    "Настройки ИИ",
                    f"Не удалось сохранить свой API-ключ в системном хранилище: {safe_err}",
                )
                return
            self._init_gpt_client()
            self._apply_gpt_to_widgets()

    def _apply_gpt_to_widgets(self):
        effective_enabled = bool(self.gpt_enabled and (self.gpt_api_key or self.gpt_client))
        effective_auto = bool(effective_enabled and self.gpt_auto_enabled)
        client = self.gpt_client if effective_enabled else None
        for widget in (
            getattr(self, "interpretation_widget", None),
            getattr(self, "global_interpretation_widget", None),
        ):
            if widget is None or not hasattr(widget, "set_llm"):
                continue
            try:
                widget.set_llm(
                    client,
                    self.gpt_model,
                    effective_enabled,
                    fallback_model=self.gpt_fallback_model,
                    auto_enabled=effective_auto,
                    base_url=self.gpt_base_url,
                    api_key=self.gpt_api_key if effective_enabled else "",
                    key_source=self.gpt_key_source,
                )
            except TypeError:
                widget.set_llm(
                    client,
                    self.gpt_model if effective_enabled else None,
                    effective_enabled,
                )

    @staticmethod
    def _derive_merged_colony_name(paths: List[Path]) -> str:
        """Сформировать осмысленное название объединённой семьи по именам файлов или общей папке."""
        if not paths:
            return "Объединённая семья"
        norm_paths = [Path(p) for p in paths]
        if len(norm_paths) == 1:
            stem = norm_paths[0].stem.strip()
            if not stem:
                return "Объединённая семья"
            if re.fullmatch(r"\d+[а-яА-Яa-zA-Z]?", stem):
                return f"Семья {stem}"
            return stem

        stems = [p.stem.strip() for p in norm_paths]
        prefix = os.path.commonprefix(stems)

        if prefix and prefix[-1].isdigit():
            if any(len(s) > len(prefix) and s[len(prefix)].isdigit() for s in stems):
                prefix = re.sub(r"\d+$", "", prefix)

        prev = None
        while prefix and prefix != prev:
            prev = prefix
            prefix = re.sub(r"[\s_\-\.]+$", "", prefix)
            prefix = re.sub(
                r"[\s_\-\.]+(?:лист|стр|страница|часть|скан|крыло|фото|page|part|scan|wing|img|pic|sheet|p|s)\d*$",
                "",
                prefix,
                flags=re.IGNORECASE,
            )
            prefix = re.sub(r"[\s_\-\.]+$", "", prefix)

        generic_stems = {
            "", "img", "image", "scan", "скан", "dsc", "dcim", "photo", "foto", "фото",
            "pic", "picture", "wing", "wings", "крыло", "крылья", "file", "файл",
            "frame", "shot", "cam", "raw", "crop", "cut", "лист", "стр", "part", "page",
        }

        if prefix.lower() not in generic_stems:
            if re.fullmatch(r"\d+[а-яА-Яa-zA-Z]?", prefix) or len(prefix) <= 2:
                return f"Семья {prefix}"
            return prefix

        parents = {p.parent for p in norm_paths}
        if len(parents) == 1:
            folder_name = next(iter(parents)).name.strip()
            low_folder = folder_name.lower()
            generic_folders = generic_stems | {
                "tmp", "temp", "desktop", "downloads", "documents", "pictures",
                "photos", "images", "scans", "new folder", "новая папка",
                "загрузки", "рабочий стол", "документы", "изображения", "data",
            }
            is_temp_dir = bool(re.fullmatch(r"tmp[a-z0-9_]{5,}", low_folder))
            if folder_name and low_folder not in generic_folders and not is_temp_dir:
                if re.fullmatch(r"\d+[а-яА-Яa-zA-Z]?", folder_name):
                    return f"Семья {folder_name}"
                return folder_name

        return f"{norm_paths[0].stem} (+{len(norm_paths) - 1} ф.)"

    def _collect_merged_colony(self) -> Tuple[List[Wing], dict]:
        """Собрать крылья объединённой семьи в визуальном порядке левого списка файлов."""
        ordered_paths: List[str] = []
        checked_paths: List[str] = []
        for i in range(self.file_list.count()):
            it = self.file_list.item(i)
            if it is None:
                continue
            p_str = it.data(Qt.UserRole)
            if not p_str:
                continue
            p_str = str(p_str)
            ordered_paths.append(p_str)
            if it.checkState() == Qt.Checked:
                checked_paths.append(p_str)

        if not ordered_paths and self.images:
            ordered_paths = list(self.images.keys())

        if checked_paths:
            selected_path_strs = checked_paths
            selection_mode = "checked"
        else:
            selected_path_strs = ordered_paths
            selection_mode = "all"

        wings: List[Wing] = []
        wing_sources: List[Tuple[str, str, int]] = []
        paths_with_wings: List[Path] = []
        selected_paths: List[Path] = []
        ref_w = 0
        ref_h = 0
        hindwing_measurements = {"hamuli_counts": [], "extra_venation_flags": []}

        for path_str in selected_path_strs:
            img = self.images.get(path_str)
            if img is None:
                continue
            selected_paths.append(img.path)
            if not img.wings:
                continue
            if img.height == 0 and not _coordinates_only(img.path):
                try:
                    img.width, img.height = image_size(img.path)
                except Exception:
                    pass
            needs_calc = img.is_modified or any(getattr(w, "analysis", None) is None for w in img.wings)
            if needs_calc:
                img.analyze_all_wings()
            for key, values in hindwing_measurements.items():
                values.extend(getattr(img, key, ()) or ())
            paths_with_wings.append(img.path)
            for local_idx, w in enumerate(img.wings):
                wings.append(w)
                wing_sources.append((path_str, img.path.name, local_idx))
            if ref_w == 0 and img.width:
                ref_w, ref_h = img.width, img.height

        source_paths = paths_with_wings if paths_with_wings else selected_paths
        default_dir = source_paths[0].parent if source_paths else self.current_folder
        auto_sample_name = self._derive_merged_colony_name(source_paths)
        sources_key = tuple(str(p) for p in selected_paths)
        if sources_key != self._merged_colony_sources_key:
            self._merged_colony_sources_key = sources_key
            self._merged_colony_custom_name = ""
        if self.single_wing_mode:
            paths_key = make_merged_paths_key(selected_paths) if selected_paths else None
            if paths_key != self._merged_paths_key:
                self._merged_paths_key = paths_key
                saved_meta = load_merged_meta_cache(paths_key) if paths_key is not None else {}
                for field in FAMILY_FIELDS:
                    setattr(self, f"_merged_{field}", saved_meta.get(field, ""))
        sample_name = self._merged_colony_custom_name or auto_sample_name

        meta = {
            "sample_name": sample_name,
            "caste": self.caste,
            "science_mode": self.science_mode,
            "auto_sample_name": auto_sample_name,
            **self._get_merged_family_meta(),
            "source_paths": source_paths,
            "source_files": [p.name for p in source_paths],
            "wing_sources": wing_sources,
            "default_dir": default_dir,
            "selection_mode": selection_mode,
            "selected_count": len(selected_paths),
            "files_with_wings": len(paths_with_wings),
            "ref_width": ref_w,
            "ref_height": ref_h,
        }
        meta.update(hindwing_measurements)
        return wings, meta

    def _sync_graphs_export_context(self, meta: Optional[dict] = None):
        """Передать в GraphsWidget папку сохранения и имя пробы по умолчанию для экспорта PNG."""
        if not hasattr(self, "graphs_widget") or not hasattr(self.graphs_widget, "set_export_context"):
            return
        if self.single_wing_mode:
            if not isinstance(meta, dict):
                saved_custom = self._merged_colony_custom_name
                _, meta = self._collect_merged_colony()
                if saved_custom and not self._merged_colony_custom_name:
                    self._merged_colony_custom_name = saved_custom
            save_dir = self._get_start_folder()
            sample_name = self._merged_colony_custom_name or meta.get("sample_name") or "Семья"
            self.graphs_widget.set_export_context(save_dir, sample_name)
        else:
            if self.current_image and getattr(self.current_image, "path", None):
                self.graphs_widget.set_export_context(
                    self._get_start_folder(),
                    self.current_image.path.stem,
                )
            else:
                self.graphs_widget.set_export_context(self._get_start_folder(), "")

    def _on_merged_name_changed(self, name: str):
        """Синхронизировать отредактированное название объединённой семьи с интерпретацией, графиками и сводной таблицей."""
        cleaned = (name or "").strip()
        self._merged_colony_custom_name = cleaned
        meta = None
        if self.single_wing_mode:
            saved_custom = self._merged_colony_custom_name
            _, meta = self._collect_merged_colony()
            if saved_custom and not self._merged_colony_custom_name:
                self._merged_colony_custom_name = saved_custom
        if hasattr(self.interpretation_widget, "set_merged_sample_name"):
            effective_name = cleaned
            if not effective_name and isinstance(meta, dict):
                effective_name = meta.get("sample_name", "")
            self.interpretation_widget.set_merged_sample_name(effective_name)
        self._sync_graphs_export_context(meta=meta)
        self._update_batch_widget()

    def _collect_all_wings(self):
        """Собрать крылья объединённой пробы (обратная совместимость)."""
        wings, meta = self._collect_merged_colony()
        return wings, meta.get("ref_width", 0), meta.get("ref_height", 0)

    def _update_batch_widget(self):
        """Обновить сводную таблицу (с учётом объединённой семьи в режиме single_wing_mode)."""
        merged_entry = None
        if self.single_wing_mode:
            wings, meta = self._collect_merged_colony()
            if wings:
                merged_entry = {
                    "name": meta["sample_name"],
                    "wings": wings,
                    "files_count": len(meta["source_paths"]),
                    "target_breed": self.target_breed,
                    "caste": meta.get("caste", self.caste),
                    **self._get_merged_family_meta(),
                }
        try:
            self.batch_widget.update_batch_results(
                self.images,
                merged_entry=merged_entry,
                breed_score_mode=self.breed_score_mode,
                mating_mode=self.mating_mode,
                target_breed=self.target_breed,
            )
        except TypeError:
            self.batch_widget.update_batch_results(self.images)

    def _update_analysis_widget(self):
        """Обновить анализ и графики с учётом режима объединения в 1 семью."""
        if self.single_wing_mode:
            agg_wings, meta = self._collect_merged_colony()
            self._sync_graphs_export_context(meta=meta)
            try:
                self.analysis_widget.update_statistics(
                    agg_wings if agg_wings else [],
                    target_breed=self.target_breed,
                    aggregate_meta=meta,
                    mating_mode=getattr(self, "mating_mode", "purebred"),
                    breed_score_mode=self.breed_score_mode,
                )
            except TypeError:
                self.analysis_widget.update_statistics(
                    agg_wings if agg_wings else [],
                    target_breed=self.target_breed,
                )
        else:
            self._sync_graphs_export_context(meta=None)
            try:
                self.analysis_widget.update_statistics(
                    self.current_image,
                    target_breed=self.target_breed,
                    aggregate_meta=None,
                    mating_mode=getattr(self, "mating_mode", "purebred"),
                    breed_score_mode=self.breed_score_mode,
                )
            except TypeError:
                self.analysis_widget.update_statistics(
                    self.current_image,
                    target_breed=self.target_breed,
                )

    def _update_interpretation_widgets(self):
        """Обновить интерпретацию (по текущей/объединённой семье и общую)."""
        if self.single_wing_mode:
            agg_wings, meta = self._collect_merged_colony()
            try:
                self.interpretation_widget.update_interpretation(
                    agg_wings if agg_wings else [],
                    target_breed=self.target_breed,
                    aggregate_meta=meta,
                    breed_score_mode=self.breed_score_mode,
                )
            except TypeError:
                self.interpretation_widget.update_interpretation(
                    agg_wings if agg_wings else [],
                    target_breed=self.target_breed,
                )
        else:
            try:
                self.interpretation_widget.update_interpretation(
                    self.current_image,
                    target_breed=self.target_breed,
                    aggregate_meta=None,
                    breed_score_mode=self.breed_score_mode,
                )
            except TypeError:
                self.interpretation_widget.update_interpretation(
                    self.current_image,
                    target_breed=self.target_breed,
                )

        if self.tab_widget.currentWidget() is self.global_interpretation_widget:
            self._update_global_interpretation(force=True)
        else:
            if self.single_wing_mode:
                self.global_interpretation_widget.set_message(
                    "Режим «Объединить в 1 семью»: сводный отчёт открыт во вкладке «🐝 Интерпретация»."
                )
            else:
                self.global_interpretation_widget.set_message("Откройте вкладку \"🌐 Общая интерпретация\" для расчёта.")

    def _update_global_interpretation(self, force: bool = False):
        if self.single_wing_mode:
            self.global_interpretation_widget.set_message(
                "Режим «Объединить в 1 семью»: сводный отчёт открыт во вкладке «🐝 Интерпретация»."
            )
            return
        if not force and self.tab_widget.currentWidget() is not self.global_interpretation_widget:
            return
        try:
            self.global_interpretation_widget.update_global(
                self.images,
                self.single_wing_mode,
                breed_score_mode=self.breed_score_mode,
                mating_mode=self.mating_mode,
                target_breed=self.target_breed,
            )
        except TypeError:
            self.global_interpretation_widget.update_global(self.images, self.single_wing_mode)

    def _save_current(self):
        """Сохранить текущий TPS с защитой от неполных крыльев (NaN)"""
        if not self.current_image:
            return
        self._save_tps(self.current_image)

    def _save_all(self) -> bool:
        """Сохранить все TPS"""
        saved = 0
        failed = 0
        for img_data in self.images.values():
            if img_data.wings or img_data.is_modified:
                if self._save_tps(img_data):
                    saved += 1
                else:
                    failed += 1
        if failed:
            self.statusBar().showMessage(f"Не удалось сохранить {failed} из {saved + failed}.")
            return False
        self.statusBar().showMessage(f"💾 Сохранено файлов: {saved}")
        return True

    @staticmethod
    def _snap_wings_to_integer_pixels(img_data: ImageData, include_gt: bool = False):
        """Округлить координаты точек крыльев до целых пикселей (1:1 совместимость с tpsDig2 и Excel в. 2.5)."""
        if not img_data or not img_data.wings:
            return
        attrs = ("points", "points_yolo", "points_stage1", "points_stage2", "points_gt") if include_gt else (
            "points", "points_yolo", "points_stage1", "points_stage2"
        )
        for wing in img_data.wings:
            for attr in attrs:
                pts_list = getattr(wing, attr, None)
                if pts_list:
                    for pt in pts_list:
                        if math.isfinite(pt.x) and math.isfinite(pt.y):
                            pt.x = float(round(pt.x))
                            pt.y = float(round(pt.y))

    @staticmethod
    def _is_foreign_tps(img_data: Optional[ImageData], tps_path: Optional[Path]) -> bool:
        """Считать TPS своим только при наличии актуального файла проекта."""
        if img_data is None:
            return tps_path is not None
        if img_data.is_external_tps or img_data.ignore_external_tps:
            return True
        return tps_path is not None and not project_owns_tps(img_data, tps_path)

    @staticmethod
    def _tps_write_requires_lab(image: ImageData, target: Path) -> bool:
        return image.landmark_mode == 19 or (target.exists() and inspect_tps_format(target)["landmark_mode"] == 19)

    def _auto_save_tps(self, img_data: Optional[ImageData] = None) -> bool:
        target = img_data or self.current_image
        if not target or _coordinates_only(target.path) or not target.path.exists():
            return False
        if not self._check_scan_version(target):
            return False
        existing = self._find_tps_for_image(target.path)
        if self._is_foreign_tps(target, existing):
            return False
        tps = existing or neighboring_tps_path(target.path)
        if existing is None and tps_reserved_by_sibling(target.path, tps):
            return False
        exportable = [wing for wing in target.wings if not wing.template_points_pending]
        if any(
            wing.is_enabled and (
                len(wing.get_active_points()) != NUM_POINTS
                or not all(math.isfinite(x) and math.isfinite(y) for x, y in wing.get_active_points())
            )
            for wing in exportable
        ):
            return False
        try:
            if exportable or existing:
                if self._tps_write_requires_lab(target, tps) and not self._check_feature("landmarks_19"):
                    return False
                if target.landmark_mode != 19 and not target.tps_preserve_precision:
                    self._snap_wings_to_integer_pixels(target)
                save_tps_from_image(target, tps, integer_pixels=not target.tps_preserve_precision)
            elif not target.wings and not tps.with_suffix(".nw.json").exists():
                return False
            save_project(target, tps)
            target.is_modified = False
            return True
        except (OSError, ValueError):
            return False

    def _save_tps(self, img_data) -> bool:
        """Сохранить разметку после явного выбора пользователя."""
        if self._recognition_busy():
            self.statusBar().showMessage("Дождитесь завершения распознавания перед сохранением разметки.")
            return False
        if not img_data or not self._check_scan_version(img_data):
            return False
        if getattr(img_data, "landmark_mode", 8) == 19 and _coordinates_only(img_data.path):
            self.statusBar().showMessage("Для этой пробы выберите «Инструменты» и «Экспорт 19 точек».")
            return False
        if img_data.landmark_mode == 19 and not self._check_feature("landmarks_19"):
            return False
        updated = copy.deepcopy(img_data)
        incomplete_indices = [
            idx for idx, wing in enumerate(updated.wings)
            if not wing.template_points_pending and (
                len(wing.get_active_points()) != NUM_POINTS
                or not all(math.isfinite(x) and math.isfinite(y) for x, y in wing.get_active_points())
            )
        ]
        if incomplete_indices:
            nums = ", ".join(f"№{idx + 1}" for idx in incomplete_indices)
            reply = QMessageBox.question(
                self, "Неполная разметка крыла",
                f"У крыльев {nums} отсутствуют точки. Для записи в TPS нужны все 8 точек. "
                "Сохранить без неполных крыльев?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return False
            updated.wings = [wing for idx, wing in enumerate(updated.wings) if idx not in incomplete_indices]

        existing = self._find_tps_for_image(img_data.path)
        original_path = existing or neighboring_tps_path(img_data.path)
        if existing is None and tps_reserved_by_sibling(img_data.path, original_path):
            self.statusBar().showMessage("Имя файла TPS занято разметкой другого скана.")
            return False
        target = original_path
        original_hash = None
        save_copy = False
        try:
            if existing and self._is_foreign_tps(img_data, existing):
                original_hash = tps_fingerprint(existing)
                box = QMessageBox(self)
                box.setIcon(QMessageBox.Question)
                box.setWindowTitle("Сохранение защищённой разметки")
                box.setText(f"Файл «{existing.name}» защищён. Выберите, куда записать изменения.")
                copy_button = box.addButton("Сохранить копию...", QMessageBox.AcceptRole)
                overwrite_button = box.addButton("Перезаписать (с резервной копией .bak)", QMessageBox.ActionRole)
                box.addButton("Отмена", QMessageBox.RejectRole)
                box.setDefaultButton(copy_button)
                box.exec_()
                if box.clickedButton() not in (copy_button, overwrite_button):
                    return False
                save_copy = box.clickedButton() is copy_button
                updated.tps_preserve_precision = True
                if save_copy:
                    chosen, _ = QFileDialog.getSaveFileName(
                        self, "Сохранить копию разметки",
                        str(self._get_dialog_dir() / f"{img_data.path.stem}_nw.tps"),
                        "Файлы TPS (*.tps)",
                        options=QFileDialog.DontUseNativeDialog,
                    )
                    if not chosen:
                        return False
                    target = Path(chosen)
                    if target.suffix.lower() != ".tps":
                        target = target.with_suffix(".tps")
                    if target.resolve() == original_path.resolve() or (
                        target.exists() and target.samefile(original_path)
                    ):
                        QMessageBox.warning(self, "Сохранение копии", "Укажите новое имя для копии.")
                        return False
                    if target != Path(chosen) and os.path.lexists(target):
                        if QMessageBox.question(
                            self, "Сохранение копии",
                            f"Файл «{target.name}» уже существует. Перезаписать его с резервной копией?",
                            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
                        ) != QMessageBox.Yes:
                            return False
            if self._find_tps_for_image(img_data.path) != existing or (
                original_hash is not None and tps_fingerprint(original_path) != original_hash
            ):
                raise OSError("Разметка на диске изменилась. Откройте скан заново.")
            needs_lab = self._tps_write_requires_lab(updated, target)
            if needs_lab and not self._check_feature("landmarks_19"):
                return False
            if updated.landmark_mode != 19 and not updated.tps_preserve_precision:
                self._snap_wings_to_integer_pixels(updated)
            create_backup = bool(original_hash or save_copy)
            if create_backup and updated.landmark_mode == 19:
                backup_once(target, check_access=require_tps19_write_access)
                create_backup = False
            save_tps_from_image(
                updated, target, integer_pixels=not updated.tps_preserve_precision,
                create_backup=create_backup,
                expected_fingerprint=None if save_copy else original_hash,
            )
            if save_copy:
                self._remember_dialog_dir(target.parent)
            else:
                updated.analyze_all_wings()
                save_project(updated, target)
                if incomplete_indices:
                    self._discard_edit_history({str(img_data.path)}, selection_only=True)
                img_data.wings = updated.wings
                img_data.is_external_tps = False
                img_data.ignore_external_tps = False
                img_data.measurement_source = None
                img_data._unsaved_auto_state = None
                img_data._aek_imported = False
                img_data.source_format = "tps"
                img_data.tps_preserve_precision = updated.tps_preserve_precision
                img_data.external_tps_fingerprint = None
                img_data.tps_load_warning = ""
                if self.current_image is img_data:
                    self._update_display()
                    self._update_analysis_widget()
                    self._update_interpretation_widgets()
                self._update_batch_widget()
            img_data.is_modified = False
            self._update_tps_source_banner()
            self.statusBar().showMessage(f"💾 Точки сохранены в «{target.name}». Фото не изменено.")
            return True
        except Tps19LicenseError as exc:
            self.statusBar().showMessage(str(exc))
            return False
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Ошибка сохранения TPS", f"Не удалось сохранить {img_data.path.name}:\n{exc}")
            return False

    def _export_pdf(self):
        """Сохранить PDF-паспорт семьи с верхней панели или из меню."""
        mating_mode = (
            self.interpretation_widget.get_mating_mode()
            if hasattr(self.interpretation_widget, "get_mating_mode")
            else getattr(self.interpretation_widget, "mating_mode", "purebred")
        )
        if self.single_wing_mode:
            agg_wings, _ = self._collect_merged_colony()
            if not agg_wings:
                QMessageBox.warning(self, "PDF-Паспорт", "Сначала загрузите и обработайте крылья.")
                return
            try:
                self.analysis_widget._export_to_pdf(mating_mode=mating_mode)
            except TypeError:
                self.analysis_widget._export_to_pdf()
            return

        if not self.current_image or not self.current_image.wings:
            QMessageBox.warning(
                self,
                "PDF-Паспорт",
                "Нет распознанных крыльев для создания PDF-Паспорта.\n"
                "Откройте скан и нажмите «⚡ Обработать»."
            )
            return
        try:
            self.analysis_widget._export_to_pdf(mating_mode=mating_mode)
        except TypeError:
            self.analysis_widget._export_to_pdf()

    def _export_apiary_pdfs(self):
        if not self._check_feature("batch_pdf_book"):
            return
        entries = []
        for image in self.images.values():
            if not any(
                wing.is_enabled and not wing.template_points_pending
                and wing.analysis is not None and wing.analysis.is_valid
                for wing in image.wings
            ):
                continue
            entries.append({
                "name": image.path.stem,
                "data": copy.copy(image),
                **{field: getattr(image, field) for field in FAMILY_FIELDS},
                "subtitle": f"Файл: {image.path.name}",
            })
        title = "PDF-паспорта пасеки"
        if not entries:
            QMessageBox.information(self, title, "Нет семей с измеренными крыльями.")
            return

        def restrict_export_modes():
            manager = LicenseManager()
            drone_allowed = manager.check_feature("drone_mode")[0]
            science_allowed = manager.check_feature("mahalanobis_cva")[0]
            for entry in entries:
                _restrict_scan_modes(entry["data"], drone_allowed, science_allowed)

        restrict_export_modes()
        box = QMessageBox(self)
        box.setWindowTitle(title)
        box.setText("Как сохранить паспорта семей?")
        book_button = box.addButton("Единый PDF-сборник", QMessageBox.AcceptRole)
        folder_button = box.addButton("Отдельные PDF в папку", QMessageBox.ActionRole)
        cancel_button = box.addButton("Отмена", QMessageBox.RejectRole)
        box.setEscapeButton(cancel_button)
        box.exec_()
        choice = box.clickedButton()
        options = {
            "target_breed": self.target_breed,
            "breed_score_mode": self.breed_score_mode,
            "mating_mode": self.mating_mode,
            "p4_style": self.p4_style,
        }
        try:
            if choice is book_button:
                selected, _ = QFileDialog.getSaveFileName(
                    self, title, str(self._get_dialog_dir() / "Паспорта пасеки.pdf"), "PDF (*.pdf)",
                    options=QFileDialog.DontUseNativeDialog,
                )
            elif choice is folder_button:
                selected = QFileDialog.getExistingDirectory(
                    self, title, str(self._get_dialog_dir()),
                    options=QFileDialog.ShowDirsOnly | QFileDialog.DontUseNativeDialog,
                )
            else:
                return
            if not selected:
                return
            target = Path(selected)
            if choice is book_button and target.suffix.lower() != ".pdf":
                target = target.with_name(f"{target.name}.pdf")
                if target.exists() and QMessageBox.question(
                    self, title, f"Заменить файл «{target.name}»?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
                ) != QMessageBox.Yes:
                    return

            if not self._check_feature("batch_pdf_book"):
                return
            restrict_export_modes()
            if choice is book_button:
                self._remember_dialog_dir(target.parent)
                saved = generate_apiary_pdf_book(entries, target, **options)
                message = f"Сборник сохранён.\n{saved}"
            else:
                self._remember_dialog_dir(target)
                saved = export_apiary_pdf_folder(entries, target, **options)
                message = f"Сохранено паспортов: {len(saved)}.\nПапка: {target}"
        except Exception as exc:
            QMessageBox.critical(self, title, f"Не удалось сохранить паспорта.\n{exc}")
            return
        QMessageBox.information(self, title, message)

    def _export_excel(self):
        """Экспорт в Excel"""
        if not self.current_image and not self.single_wing_mode:
            return
        self.analysis_widget._export_to_excel()

    @staticmethod
    def _sanitize_aek_filename(name: str, fallback: str = "Семья") -> str:
        """Очистить строку для безопасного использования в имени файла .aek."""
        cleaned = re.sub(r'[\\/:*?"<>|\r\n\t]+', "_", (name or "").strip())
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
        return cleaned or fallback

    @staticmethod
    def _resolve_aek_image_path(aek_path: Path, raw_l1: str) -> Optional[Path]:
        """Найти исходное изображение скана по строке L1 из файла .aek."""
        l1 = (raw_l1 or "").strip().strip('"').strip("'")
        if not l1:
            return None

        # 1. Пробуем точный путь L1 (абсолютный или относительный к папке .aek)
        candidates: List[Path] = [Path(l1)]
        if not Path(l1).is_absolute():
            candidates.append(aek_path.parent / l1)
        for cand in candidates:
            try:
                if cand.is_file() and cand.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS:
                    return cand
            except OSError:
                continue

        # 2. Пробуем файл с тем же именем рядом с .aek (учитываем Windows-пути на POSIX)
        l1_name = PureWindowsPath(l1).name
        if l1_name:
            sibling = aek_path.parent / l1_name
            try:
                if sibling.is_file() and sibling.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS:
                    return sibling
            except OSError:
                pass
            target_cf = l1_name.casefold()
            try:
                for entry in aek_path.parent.iterdir():
                    if (
                        entry.is_file()
                        and entry.name.casefold() == target_cf
                        and entry.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS
                    ):
                        return entry
            except OSError:
                pass

        return None

    def _find_existing_image_key(self, target_path: Path) -> Optional[str]:
        """Найти ключ уже загруженного в self.images файла по точному или каноническому пути."""
        exact = str(target_path)
        if exact in self.images:
            return exact
        try:
            target_res = str(target_path.resolve())
        except OSError:
            return None
        for key in self.images:
            try:
                if str(Path(key).resolve()) == target_res:
                    return key
            except OSError:
                continue
        return None

    def _select_file_list_path(self, path_str: str) -> bool:
        """Выбрать строку в self.file_list по пути без лишнего срабатывания сигналов."""
        self.file_list.blockSignals(True)
        try:
            for row in range(self.file_list.count()):
                it = self.file_list.item(row)
                if it is not None and str(it.data(Qt.UserRole)) == path_str:
                    self.file_list.setCurrentRow(row)
                    return True
        finally:
            self.file_list.blockSignals(False)
        return False

    def import_aek_file(
        self,
        aek_path: Path,
        attach_to_current: bool = False,
        interactive: bool = False,
    ) -> bool:
        """
        Импортировать файл разметки .aek (программа «Порода пчел 1.0.2»).

        Порядок поиска изображения:
        1) точный путь L1 из файла .aek;
        2) файл с тем же именем рядом с .aek;
        3) привязка к текущему открытому скану (если attach_to_current=True или подтверждено в диалоге);
        4) автономный импорт только координат .aek (width=0, height=0) с переключением на вкладку анализа.
        """
        aek_path = Path(aek_path)
        if not aek_path.is_file():
            if interactive:
                QMessageBox.warning(self, "Импорт .aek", f"Файл не найден:\n{aek_path}")
            return False

        try:
            fingerprint = tps_fingerprint(aek_path)
            parsed = parse_aek_file(aek_path)
        except Exception as exc:
            if interactive:
                QMessageBox.critical(
                    self,
                    "Ошибка импорта .aek",
                    f"Не удалось прочитать файл «{aek_path.name}»:\n{exc}",
                )
            return False

        raw_l1 = str((parsed or {}).get("image_path") or "").strip()
        found_img = self._resolve_aek_image_path(aek_path, raw_l1)

        def load_coordinates(image):
            count = load_aek_into_image(aek_path, image)
            image._unsaved_auto_state = None
            if not _coordinates_only(image.path) and self._find_tps_for_image(image.path) is not None:
                image.ignore_external_tps = True
            try:
                load_imported_measurements(image, aek_path, fingerprint)
            except (OSError, ValueError):
                image.tps_load_warning = "Не удалось прочитать замеры пробы из .nw.json."
            return count

        def may_replace(image):
            return self._confirm_replacing_edits(image, "Импорт .aek", interactive=interactive)

        # Случай 1: исходное изображение найдено на диске
        if found_img is not None:
            existing_key = self._find_existing_image_key(found_img)
            if existing_key is None:
                added = self._append_image_paths(
                    [found_img],
                    check_new=bool(self._get_checked_file_paths()),
                )
                target_key = added[0] if added else str(found_img)
            else:
                target_key = existing_key
                if not may_replace(self.images[target_key]):
                    return False

            self._select_file_list_path(target_key)
            if self.current_image is None or str(self.current_image.path) != target_key or self.pixmap_item is None:
                self._load_current_image()

            img_data = self.images.get(target_key)
            if img_data is None:
                return False

            try:
                wings_loaded = load_coordinates(img_data)
            except Exception as exc:
                if interactive:
                    QMessageBox.critical(
                        self,
                        "Ошибка импорта .aek",
                        f"Не удалось загрузить координаты из «{aek_path.name}»:\n{exc}",
                    )
                return False

            img_data._aek_imported = True
            self._discard_edit_history({str(img_data.path)})
            img_data.is_processed = True
            img_data.is_modified = False
            self.current_image = img_data

            self._update_tps_source_banner()
            self._refresh_file_list_labels()
            self._update_display()
            self.view.fit_in_view()
            self._update_analysis_widget()
            self._update_interpretation_widgets()
            self._update_batch_widget()
            self.statusBar().showMessage(
                f"📂 Импортировано .aek ({wings_loaded} крыл.) -> {img_data.path.name}"
            )
            return True

        # Случай 2: скан из L1 не найден, но уже открыто реальное изображение
        can_attach_current = (
            self.current_image is not None
            and not _coordinates_only(self.current_image.path)
        )
        should_attach = False
        if can_attach_current:
            if attach_to_current:
                should_attach = True
            elif interactive:
                l1_label = PureWindowsPath(raw_l1).name if raw_l1 else "не указан"
                reply = QMessageBox.question(
                    self,
                    "Исходный скан не найден",
                    f"Изображение «{l1_label}» из файла «{aek_path.name}» не найдено на диске.\n\n"
                    f"Привязать разметку к текущему открытому скану «{self.current_image.path.name}»?\n\n"
                    "• «Да» - наложить координаты крыльев на текущее изображение.\n"
                    "• «Нет» - импортировать только координаты .aek без картинки (анализ, графики и интерпретация будут доступны).",
                    QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel,
                    QMessageBox.Yes,
                )
                if reply == QMessageBox.Cancel:
                    return False
                should_attach = (reply == QMessageBox.Yes)

        if should_attach and self.current_image is not None:
            img_data = self.current_image
            if not may_replace(img_data):
                return False
            try:
                wings_loaded = load_coordinates(img_data)
            except Exception as exc:
                if interactive:
                    QMessageBox.critical(
                        self,
                        "Ошибка импорта .aek",
                        f"Не удалось загрузить координаты из «{aek_path.name}»:\n{exc}",
                    )
                return False

            img_data._aek_imported = True
            self._discard_edit_history({str(img_data.path)})
            img_data.is_processed = True
            img_data.is_modified = False

            self._update_tps_source_banner()
            self._refresh_file_list_labels()
            self._update_display()
            self._update_analysis_widget()
            self._update_interpretation_widgets()
            self._update_batch_widget()
            self.statusBar().showMessage(
                f"📂 Импортировано .aek ({wings_loaded} крыл.) -> {img_data.path.name}"
            )
            return True

        # Случай 3: автономный импорт только координат .aek (без изображения скана)
        existing_key = self._find_existing_image_key(aek_path)
        if existing_key is not None and not may_replace(self.images[existing_key]):
            return False
        img_data = ImageData(path=aek_path, width=0, height=0)
        try:
            wings_loaded = load_coordinates(img_data)
        except Exception as exc:
            if interactive:
                QMessageBox.critical(
                    self,
                    "Ошибка импорта .aek",
                    f"Не удалось загрузить координаты из «{aek_path.name}»:\n{exc}",
                )
            return False

        img_data._aek_imported = True
        img_data.is_processed = True
        img_data.is_modified = False

        if existing_key is not None:
            self._discard_edit_history({existing_key})
        self._show_coordinate_sample(img_data)
        self.statusBar().showMessage(
            f"📂 Импортировано .aek ({wings_loaded} крыл., без изображения скана): {aek_path.name}"
        )
        return True

    def _show_coordinate_sample(self, img_data: ImageData):
        path_str = str(img_data.path)
        existing_key = self._find_existing_image_key(img_data.path)
        if existing_key is not None:
            path_str = existing_key
            self._discard_edit_history({path_str}, selection_only=True)
        self.images[path_str] = img_data

        found_row = -1
        for row in range(self.file_list.count()):
            it = self.file_list.item(row)
            if it is not None and str(it.data(Qt.UserRole)) == path_str:
                found_row = row
                break

        check_new = bool(self._get_checked_file_paths())
        self.file_list.blockSignals(True)
        try:
            if found_row < 0:
                mark = "✓" if img_data.wings else "○"
                item = QListWidgetItem(f"{mark} {self.file_list.count() + 1}) {img_data.path.name}")
                item.setData(Qt.UserRole, path_str)
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked if check_new else Qt.Unchecked)
                self.file_list.addItem(item)
                found_row = self.file_list.count() - 1
            self.file_list.setCurrentRow(found_row)
        finally:
            self.file_list.blockSignals(False)

        self._last_checked_paths = tuple(self._get_checked_file_paths())
        self._merged_colony_custom_name = ""
        self._refresh_file_list_labels()
        self._load_current_image()
        self._update_batch_widget()

        analysis_idx = self.tab_widget.indexOf(self.analysis_widget)
        if analysis_idx >= 0:
            self.tab_widget.setCurrentIndex(analysis_idx)

    def _open_license_dialog(self):
        dialog = LicenseDialog(self)
        dialog.license_changed.connect(self._on_license_changed)
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.open()

    def _on_license_changed(self, status=None):
        manager = LicenseManager()
        drone_allowed = manager.check_feature("drone_mode")[0]
        science_allowed = manager.check_feature("mahalanobis_cva")[0]
        for img in self.images.values():
            _restrict_scan_modes(img, drone_allowed, science_allowed)
        if not drone_allowed:
            self.caste = "worker"
            self.analysis_widget.set_caste(self.caste, refresh=False)
        if not science_allowed:
            self.science_mode = False
            self.analysis_widget.set_science_mode(self.science_mode, refresh=False)
        self._refresh_analysis_modes()
        if self.apiary_db_widget is not None:
            self.apiary_db_widget.sync_license_state()

    def _check_feature(self, feature: str, page=None) -> bool:
        allowed, message = LicenseManager().check_feature(feature)
        self.statusBar().showMessage(message, 8000)
        if page is not None:
            page.status_label.setText(message)
        return allowed

    def _check_apiary_db_access(self) -> bool:
        return self._check_feature("apiary_db", self.apiary_db_widget)

    def _save_current_morphometry_to_apiary_db(self, colony_id: int):
        page = self.apiary_db_widget
        if page is None or not self._check_feature("apiary_db", page):
            return
        self._update_analysis_widget()
        widget = self.analysis_widget
        result = widget.last_result
        if result is None or not result.assessment_count:
            page.status_label.setText("Для записи откройте пробу с измеренными крыльями.")
            return
        if widget.aggregate_mode:
            paths = widget.aggregate_meta["source_paths"]
            wings = widget.current_data
        else:
            paths = [widget.current_data.path]
            wings = widget.current_data.wings
        active = [wing for wing in wings if wing.is_enabled and not wing.template_points_pending]
        has_19 = all(len(getattr(wing, "points_19", ())) == 19 for wing in active)
        payload = result.to_summary_dict()
        payload.update(source_paths=[str(path) for path in paths], science_mode=self.science_mode)
        drone = getattr(result, "drone_result", None)
        if self.caste == "drone" and drone is None:
            page.status_label.setText("Сначала рассчитайте промеры трутней.")
            return
        hindwing = getattr(drone, "hindwing", None)
        measurements = drone if drone is not None else result
        match = drone.breed_fit_pct if drone is not None else result.breed_match_pct
        if drone is not None:
            payload["drone_result"] = drone.to_summary_dict()
            payload.update(score=0, breed_match_pct=match)
            for key in ("ci", "dsa", "hi"):
                stats = getattr(drone, key)
                for field in ("mean", "std", "cv"):
                    payload[f"{field}_{key}"] = getattr(stats, field)
        multi = getattr(result, "multivariate_result", None)
        if multi is not None:
            payload["mean_posteriors_pct"] = multi.mean_posteriors_pct
        try:
            page.db.add_morphometry_record(
                colony_id, caste=self.caste, landmark_mode=19 if has_19 else 8,
                sample_size=result.assessment_count, eval_breed=result.eval_breed_ru,
                total_score=0 if drone is not None else result.total_score,
                max_score=0 if drone is not None else result.max_possible_score,
                breed_match_pct=match, ci_mean=measurements.ci.mean, ci_std=measurements.ci.std,
                dsa_mean=measurements.dsa.mean, dsa_std=measurements.dsa.std,
                hi_mean=measurements.hi.mean, hi_std=measurements.hi.std,
                hamuli_mean=getattr(hindwing, "mean_hamuli", None),
                extra_venation_pct=getattr(hindwing, "extra_venation_pct", None),
                source_path="\n".join(map(str, paths)), payload_json=payload,
            )
            page.reload_current_colony()
            page.status_label.setText(f"Промеры записаны в историю семьи №{colony_id}.")
        except (OSError, sqlite3.Error, ValueError) as exc:
            page.status_label.setText(f"Ошибка записи промеров: {exc}")

    def _open_scutum_caliper_dialog(self, colony_id: Optional[int] = None):
        page = self.apiary_db_widget
        if not self._check_feature("scutum_caliper", page if colony_id is not None else None):
            return
        image = self.current_image
        if colony_id is not None and page is None:
            self.statusBar().showMessage("База пасеки недоступна.")
            return
        dialog = ScutumCaliperDialog(self)
        dialog.setAttribute(Qt.WA_DeleteOnClose)

        def save_measurement(measurement):
            if not self._check_feature("scutum_caliper", page if colony_id is not None else None):
                return
            if colony_id is not None and not self._check_feature("apiary_db", page):
                return
            width = measurement["scutum_width_mm"]
            queen_number = (measurement.get("queen_number") or "").strip()
            if page is not None and colony_id is not None:
                try:
                    fields = {"scutum_width_mm": width}
                    color = (measurement.get("opalith_color") or "").strip()
                    if color:
                        fields["opalith_color"] = color
                    if queen_number:
                        fields["queen_number"] = queen_number
                    page.db.upsert_colony(colony_id=colony_id, **fields)
                    if page.current_colony_id == colony_id:
                        page.reload_current_colony()
                except (ValueError, sqlite3.Error) as exc:
                    page.status_label.setText(f"Ошибка записи замера: {exc}")
                    self.statusBar().showMessage(page.status_label.text())
                    return
            elif image is not None:
                image.scutum_width_mm = width
                if queen_number:
                    image.queen_number = queen_number
                    if image is self.current_image:
                        self._update_analysis_widget()
            else:
                self.statusBar().showMessage("Для записи замера откройте пробу.")
                return
            self.statusBar().showMessage(f"Ширина скутума: {width:.3f} мм")
            if colony_id is None:
                self._save_family_project(image)

        dialog.measurement_accepted.connect(save_measurement)
        dialog.open()

    def _export_breeding_passport_360(self, colony_id: int):
        page = self.apiary_db_widget
        if page is None or not self._check_feature("breeding_passport_360", page):
            return
        selected, _ = QFileDialog.getSaveFileName(
            self, "Племенной паспорт семьи", str(self._get_dialog_dir() / f"Паспорт семьи {colony_id}.pdf"),
            "Паспорт PDF (*.pdf)",
        )
        if not selected or not self._check_feature("breeding_passport_360", page):
            return
        try:
            target = self._export_path_with_suffix(selected, ".pdf")
            if target.suffix.lower() != ".pdf":
                raise ValueError("Выберите имя файла с расширением .pdf")
            generate_breeding_passport_360_pdf(page.db, colony_id, target)
        except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
            page.status_label.setText(f"Ошибка сохранения паспорта: {exc}")
            return
        self._remember_dialog_dir(target.parent)
        page.status_label.setText(f"Паспорт сохранён: {target}")

    @staticmethod
    def _export_path_with_suffix(selected: str, suffix: str) -> Path:
        path = Path(selected)
        if not path.suffix:
            path = path.with_suffix(suffix)
            if path.exists():
                raise FileExistsError(f"Файл {path.name} уже существует. Выберите его явно или введите другое имя.")
        return path

    def _import_19pt_action(self):
        if not self._check_feature("identifly_drawwing_io"):
            return
        selected, _ = QFileDialog.getOpenFileName(
            self, "Импорт 19 точек", str(self._get_dialog_dir()),
            "19-точечная разметка (*.tps *.csv *.txt *.dw *.dw.png)",
        )
        if not selected or not self._check_feature("identifly_drawwing_io"):
            return
        path = Path(selected)
        readers = {".tps": landmarks19.load_tps19, ".csv": landmarks19.load_identifly_csv,
                   ".dw": landmarks19.load_drawwing_dw, ".txt": landmarks19.load_drawwing_dw}
        if path.name.lower().endswith(".dw.png"):
            reader = landmarks19.load_drawwing_dw
        else:
            reader = readers.get(path.suffix.lower())
        if reader is None:
            self.statusBar().showMessage("Выберите файл TPS, CSV, TXT, DW или DW.PNG.")
            return
        try:
            sources = landmarks19.drawwing_source_paths(path)
            fingerprint = files_fingerprint(sources)
        except (OSError, ValueError, csv.Error) as exc:
            self.statusBar().showMessage(f"Не удалось прочитать разметку: {exc}")
            return
        existing = self._find_existing_image_key(path)
        if existing is not None:
            opened = self.images[existing]
            if (getattr(opened, "landmark_mode", 8) == 19
                    and (opened.measurement_source is None or opened.measurement_source == (path, fingerprint))):
                self._select_file_list_path(existing)
                self._load_current_image()
                self.tab_widget.setCurrentWidget(self.analysis_widget)
                return
            if getattr(opened, "is_modified", False):
                self.statusBar().showMessage(
                    "Сначала сохраните или отмените несохранённые правки открытой пробы перед импортом 19 точек.",
                    8000,
                )
                return
        try:
            image = ImageData(path=path, is_processed=True, source_format="landmarks19")
            if path.suffix.lower() == ".tps":
                image.external_tps_fingerprint = fingerprint
                image.is_external_tps = True
                image.source_format = "tps19"
            records = reader(sources[-1])
            if not records:
                raise ValueError("В файле нет крыльев.")
            names = {r["image"] for r in records if r.get("image")}
            if len(names) > 1 and not image.is_external_tps:
                if QMessageBox.question(
                    self, "Объединить снимки в одну пробу?",
                    f"В таблице {len(names)} разных снимков. Они относятся к одной семье? "
                    "Если семей несколько, импортируйте их отдельными таблицами.",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
                ) != QMessageBox.Yes:
                    return
            image.landmark_mode = 19
            if records[0].get("dpi") is not None:
                image.dpi = records[0]["dpi"]
            if image.is_external_tps:
                image.is_mirrored = records[0]["is_mirrored"]
                scan = find_image_for_tps(path)
                if scan is not None:
                    try:
                        image.width, image.height = image_size(scan)
                    except (OSError, ValueError):
                        pass  # Точки можно анализировать и без читаемого растра.
            for record in records:
                points_19 = record["points_19"]
                points = record["points_8"]
                wing = Wing(points=[WingPoint(x, y, is_manual=True) for x, y in points],
                           points_gt=[WingPoint(x, y) for x, y in points],
                           point_sources=["manual"] * NUM_POINTS, y_origin="bottom")
                wing.points_19 = [WingPoint(x, y, is_manual=True) for x, y in points_19]
                if image.source_format == "tps19":
                    wing.external_tps_row = len(image.wings)
                wing.landmark_id = record.get("id")
                wing.landmark_image = record.get("image", "")
                image.wings.append(wing)
        except (OSError, ValueError, csv.Error) as exc:
            self.statusBar().showMessage(f"Не удалось прочитать разметку: {exc}")
            return
        message = f"Импортировано крыльев по 19 точкам: {len(image.wings)}"
        try:
            if image.is_external_tps:
                load_project(image, path, fingerprint=fingerprint)
            else:
                load_imported_measurements(image, path, fingerprint)
        except (OSError, ValueError, TypeError, KeyError):
            message += ". Не удалось прочитать настройки пробы из .nw.json."
        self._show_coordinate_sample(image)
        self._remember_dialog_dir(path.parent)
        self.statusBar().showMessage(message)

    def _export_19pt_action(self):
        if not self._check_feature("identifly_drawwing_io"):
            return
        image = self.current_image
        if not image or not image.wings or any(len(getattr(w, "points_19", ())) != 19 for w in image.wings):
            self.statusBar().showMessage("Для экспорта нужны исходные 19 точек каждого крыла.")
            return
        filters = {"19-точечная разметка (*.tps *.csv *.txt *.dw)": ".tps",
                   "IdentiFly CSV (*.csv)": ".csv", "DrawWing (*.dw *.txt)": ".dw", "TPS19 (*.tps)": ".tps"}
        selected, fmt = QFileDialog.getSaveFileName(
            self, "Экспорт 19 точек", str(self._get_dialog_dir() / f"{image.path.stem}_19"),
            ";;".join(filters),
        )
        if not selected or not self._check_feature("identifly_drawwing_io"):
            return
        try:
            target = self._export_path_with_suffix(selected, filters.get(fmt, ".csv"))
            writers = {".csv": landmarks19.save_identifly_csv, ".dw": landmarks19.save_drawwing_dw,
                       ".txt": landmarks19.save_drawwing_dw, ".tps": landmarks19.save_tps19}
            writer = writers.get(target.suffix.lower())
            if writer is None:
                raise ValueError("Выберите расширение .csv, .txt, .dw или .tps.")
            mirrored = getattr(image, "is_mirrored", False)
            records = []
            for wing in image.wings:
                points = [(p.x, p.y) if hasattr(p, "x") else tuple(p) for p in wing.points_19]
                active = wing.get_active_points()
                origin = getattr(wing, "y_origin", None)
                for index, point in zip(landmarks19.WINGSDIG8_IN_19PT, active):
                    points[index] = point
                if mirrored:
                    right_edge = image.width - 1 if image.width > 0 else 0
                    points = [(right_edge - x, y) for x, y in points]
                records.append({"points_19": points, "id": getattr(wing, "landmark_id", None),
                                "y_origin": origin,
                                "image": getattr(wing, "landmark_image", image.path.name)})
            writer(records, target, create_backup=True, image_height=image.height or None)
        except (OSError, ValueError, csv.Error) as exc:
            self.statusBar().showMessage(f"Ошибка экспорта 19 точек: {exc}")
            return
        self._remember_dialog_dir(target.parent)
        self.statusBar().showMessage(f"Разметка сохранена: {target}")

    def _import_aek_action(self):
        """Открыть диалог импорта разметки .aek (программа «Порода пчел 1.0.2»)."""
        start_dir = str(self._get_dialog_dir())
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Импорт разметки .aek (Порода пчел)",
            start_dir,
            "Файлы разметки Порода пчел (*.aek *.AEK);;Все файлы (*.*)",
            options=QFileDialog.DontUseNativeDialog,
        )
        if not file_path:
            return
        aek_path = Path(file_path)
        self._remember_dialog_dir(aek_path.parent)
        ok = self.import_aek_file(aek_path, interactive=True)
        if ok and self.current_image is not None:
            wings_cnt = len(self.current_image.wings)
            has_scan = not _coordinates_only(self.current_image.path)
            details = (
                f"Привязано изображение скана: {self.current_image.path.name}"
                if has_scan
                else "Импортированы только координаты крыльев (без изображения скана).\n"
                     "Результаты открыты во вкладке «📊 Анализ результатов»."
            )
            QMessageBox.information(
                self,
                "Импорт .aek завершён",
                f"Файл «{aek_path.name}» успешно импортирован.\n"
                f"Загружено крыльев: {wings_cnt}.\n\n"
                f"{details}",
            )

    def _choose_aek_target(self, title, default_path):
        chosen, _ = QFileDialog.getSaveFileName(
            self, title, str(default_path),
            "Файлы разметки Порода пчел (*.aek);;Все файлы (*.*)",
            options=QFileDialog.DontUseNativeDialog | QFileDialog.DontConfirmOverwrite,
        )
        if not chosen:
            return None
        path = Path(chosen)
        if path.suffix.lower() != ".aek":
            path = path.with_suffix(".aek")
        try:
            fingerprint = tps_fingerprint(path)
        except OSError as exc:
            QMessageBox.critical(self, "Экспорт в .aek", f"Не удалось проверить файл «{path.name}».\n{exc}")
            return None
        if fingerprint is not None and QMessageBox.question(
            self, "Экспорт в .aek",
            f"Файл уже существует. Заменить его с резервной копией .bak?\n{path}",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        ) != QMessageBox.Yes:
            return None
        return path, fingerprint

    def _export_aek_action(self):
        """Экспорт разметки в формат .aek (программа «Порода пчел 1.0.2»)."""
        if self.single_wing_mode:
            agg_wings, meta = self._collect_merged_colony()
            enabled_wings = [w for w in agg_wings if w.is_enabled and not w.template_points_pending]
            if not enabled_wings:
                QMessageBox.warning(
                    self,
                    "Экспорт в .aek",
                    "Нет распознанных крыльев для экспорта в .aek.\n"
                    "Откройте сканы и выполните распознавание крыльев.",
                )
                return

            default_dir = self._get_dialog_dir()
            sample_name = self._merged_colony_custom_name or meta.get("sample_name") or "Семья"
            safe_name = self._sanitize_aek_filename(sample_name, fallback="Семья")
            default_path = Path(default_dir) / f"{safe_name}.aek"

            target = self._choose_aek_target("Экспорт объединённой семьи в .aek (Порода пчел)", default_path)
            if target is None:
                return
            out_path, fingerprint = target

            source_paths = meta.get("source_paths") or []
            image_ref = str(source_paths[0]) if source_paths else sample_name
            try:
                save_aek_from_wings(
                    wings=enabled_wings,
                    image_path_str=image_ref,
                    width=int(meta.get("ref_width", 0) or 0),
                    height=int(meta.get("ref_height", 0) or 0),
                    aek_path=out_path,
                    overwrite_sha256=fingerprint,
                )
            except Exception as exc:
                QMessageBox.critical(
                    self,
                    "Ошибка экспорта в .aek",
                    f"Не удалось сохранить файл «{out_path.name}»:\n{exc}",
                )
                return

            self._remember_dialog_dir(out_path.parent)
            self.statusBar().showMessage(f"💾 Экспортировано в .aek: {out_path.name}")
            QMessageBox.information(
                self,
                "Экспорт в .aek завершён",
                f"Разметка объединённой семьи «{sample_name}» сохранена в формате программы «Порода пчел 1.0.2».\n\n"
                f"Файл: {out_path}\n"
                f"Крыльев экспортировано: {len(enabled_wings)}.",
            )
            return

        if not self.current_image or not self.current_image.wings:
            QMessageBox.warning(
                self,
                "Экспорт в .aek",
                "Нет распознанных крыльев для экспорта в .aek.\n"
                "Откройте скан и нажмите «⚡ Обработать».",
            )
            return

        enabled_wings = [w for w in self.current_image.wings if w.is_enabled and not w.template_points_pending]
        if not enabled_wings:
            QMessageBox.warning(
                self,
                "Экспорт в .aek",
                "Все крылья на текущем файле отключены (сняты галочки в списке справа).\n"
                "Включите хотя бы одно крыло для экспорта в .aek.",
            )
            return

        default_path = self._get_dialog_dir() / self.current_image.path.with_suffix(".aek").name
        target = self._choose_aek_target("Экспорт разметки в .aek (Порода пчел)", default_path)
        if target is None:
            return
        out_path, fingerprint = target

        try:
            save_aek_from_image(self.current_image, out_path, overwrite_sha256=fingerprint)
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Ошибка экспорта в .aek",
                f"Не удалось сохранить файл «{out_path.name}»:\n{exc}",
            )
            return

        self._remember_dialog_dir(out_path.parent)
        self.statusBar().showMessage(f"💾 Экспортировано в .aek: {out_path.name}")
        QMessageBox.information(
            self,
            "Экспорт в .aek завершён",
            f"Разметка файла «{self.current_image.path.name}» сохранена в формате программы «Порода пчел 1.0.2».\n\n"
            f"Файл: {out_path}\n"
            f"Крыльев экспортировано: {len(enabled_wings)}.",
        )

    def _fit_view(self):
        self.view.fit_in_view()

    def _zoom(self, factor):
        self.view._fit_mode = False
        self.view.scale(factor, factor)
        self.view._zoom = self.view.transform().m11()

    def _zoom_100(self):
        self.view._fit_mode = False
        self.view.resetTransform()
        self.view._zoom = 1.0

    def _create_update_tab(self) -> QWidget:
        """Создать постоянную вкладку «🔄 Обновление» для проверки и установки обновлений с GitHub Releases."""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(14)

        # 1. Карточка статуса версий
        status_group = QGroupBox("📦 Статус версии и обновлений")
        status_layout = QVBoxLayout(status_group)
        status_layout.setSpacing(8)

        current = Path(sys.executable)
        frozen = sys.platform == "win32" and getattr(sys, "frozen", False)
        mismatch = frozen and resolve_updated_exe_path(current, APP_VERSION) != current
        running = f"<b>Запущена версия v{html.escape(APP_VERSION)}</b>"
        if frozen:
            running += f"<br>Файл {html.escape(current.name)}"
        if mismatch:
            running += "<br>В имени остался старый номер. Установленная версия указана выше."
        self.lbl_update_current_ver = QLabel(running)
        self.lbl_update_current_ver.setWordWrap(True)
        self.lbl_update_current_ver.setTextFormat(Qt.RichText)
        if frozen:
            self.lbl_update_current_ver.setToolTip(str(current))
        status_layout.addWidget(self.lbl_update_current_ver)
        self.btn_copy_versioned_exe = QPushButton("Создать копию с верным номером версии")
        self.btn_copy_versioned_exe.setVisible(bool(mismatch))
        self.btn_copy_versioned_exe.clicked.connect(self._copy_current_exe)
        status_layout.addWidget(self.btn_copy_versioned_exe)

        self.lbl_update_latest_ver = QLabel("Обновления ещё не проверялись.")
        self.lbl_update_latest_ver.setWordWrap(True)
        self.lbl_update_latest_ver.setTextFormat(Qt.RichText)
        status_layout.addWidget(self.lbl_update_latest_ver)

        self.lbl_update_source_date = QLabel(
            f"<b>Источник обновлений:</b> GitHub Releases (<code>{html.escape(APP_GITHUB_REPO)}</code>)"
        )
        self.lbl_update_source_date.setWordWrap(True)
        self.lbl_update_source_date.setTextFormat(Qt.RichText)
        status_layout.addWidget(self.lbl_update_source_date)

        self.lbl_update_platform_hint = QLabel(
            "Автоматическая установка .exe доступна на Windows. "
            "На macOS и Linux используйте кнопку «Открыть страницу релизов на GitHub»."
        )
        self.lbl_update_platform_hint.setWordWrap(True)
        self.lbl_update_platform_hint.setVisible(sys.platform != "win32")
        status_layout.addWidget(self.lbl_update_platform_hint)

        layout.addWidget(status_group)

        # 2. Компактный блок выбора версии (откат или переустановка)
        version_group = QGroupBox(
            "⏪ Выбор версии (откат или переустановка)" if sys.platform == "win32" else "Версии на GitHub"
        )
        version_layout = QVBoxLayout(version_group)
        version_layout.setSpacing(6)

        ver_row = QHBoxLayout()
        ver_row.setSpacing(8)
        ver_row.addWidget(QLabel("Версия:"))

        self.combo_update_versions = QComboBox()
        self.combo_update_versions.setMinimumWidth(260)
        self.combo_update_versions.currentIndexChanged.connect(self._on_selected_release_changed)
        ver_row.addWidget(self.combo_update_versions, 1)

        self.btn_install_selected_version = QPushButton("⏪ Установить выбранную версию")
        self.btn_install_selected_version.setEnabled(False)
        self.btn_install_selected_version.setVisible(sys.platform == "win32")
        self.btn_install_selected_version.setToolTip(
            "Установить, переустановить или откатиться на версию, выбранную в списке"
        )
        self.btn_install_selected_version.clicked.connect(self._install_selected_release)
        ver_row.addWidget(self.btn_install_selected_version)
        version_layout.addLayout(ver_row)

        self.lbl_selected_version_hint = QLabel(
            "Нажмите «🔍 Проверить наличие обновлений», чтобы загрузить список всех доступных версий с GitHub Releases."
        )
        self.lbl_selected_version_hint.setWordWrap(True)
        self.lbl_selected_version_hint.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        self.lbl_selected_version_hint.setStyleSheet("color: #495057; font-size: 12px; padding: 2px 0;")
        version_layout.addWidget(self.lbl_selected_version_hint)

        self.chk_ignore_latest_update = QCheckBox("Не напоминать об обновлении до новой версии")
        self.chk_ignore_latest_update.setToolTip(
            "Скрыть автоматическое напоминание и красный индикатор для текущей последней версии на GitHub (ручная проверка всегда покажет обновление)"
        )
        self.chk_ignore_latest_update.toggled.connect(self._on_ignore_latest_toggled)
        version_layout.addWidget(self.chk_ignore_latest_update)

        layout.addWidget(version_group)

        # 3. Блок «📋 Что нового в версии»
        notes_group = QGroupBox("📋 Что нового в версии")
        notes_layout = QVBoxLayout(notes_group)
        self.txt_update_notes = QTextBrowser()
        self.txt_update_notes.setOpenExternalLinks(True)
        self.txt_update_notes.setHtml(self._default_release_notes_html())
        notes_layout.addWidget(self.txt_update_notes)
        layout.addWidget(notes_group, 1)

        # 3. Прогресс-бар скачивания (скрыт по умолчанию, появляется во время загрузки)
        self.update_tab_progress_box = QGroupBox("⬇ Загрузка обновления")
        prog_layout = QVBoxLayout(self.update_tab_progress_box)
        self.lbl_update_progress_status = QLabel("Подготовка к скачиванию...")
        prog_layout.addWidget(self.lbl_update_progress_status)
        self.update_tab_progress_bar = QProgressBar()
        self.update_tab_progress_bar.setRange(0, 100)
        self.update_tab_progress_bar.setValue(0)
        prog_layout.addWidget(self.update_tab_progress_bar)
        self.update_tab_progress_box.setVisible(False)
        layout.addWidget(self.update_tab_progress_box)

        # 4. Кнопки управления
        btns_layout = QHBoxLayout()
        btns_layout.setSpacing(12)

        self.btn_install_update = QPushButton("⬇ Скачать и установить обновление")
        self.btn_install_update.setEnabled(False)
        self.btn_install_update.setVisible(sys.platform == "win32")
        self.btn_install_update.setMinimumHeight(40)
        self.btn_install_update.setStyleSheet(
            "QPushButton { background-color: #2b8a3e; color: white; font-weight: bold; "
            "padding: 8px 18px; border-radius: 6px; }"
            "QPushButton:hover { background-color: #2f9e44; }"
            "QPushButton:disabled { background-color: #adb5bd; color: #f8f9fa; }"
        )
        self.btn_install_update.setToolTip(
            "Кнопка станет активной, когда на GitHub появится более новая версия программы"
        )
        self.btn_install_update.clicked.connect(self._start_pending_update)
        btns_layout.addWidget(self.btn_install_update)

        self.btn_check_update_tab = QPushButton("🔍 Проверить наличие обновлений")
        self.btn_check_update_tab.setMinimumHeight(40)
        self.btn_check_update_tab.setStyleSheet(
            "QPushButton { background-color: #1971c2; color: white; font-weight: bold; "
            "padding: 8px 16px; border-radius: 6px; }"
            "QPushButton:hover { background-color: #1c7ed6; }"
        )
        self.btn_check_update_tab.clicked.connect(lambda: self._check_for_updates(manual=True))
        btns_layout.addWidget(self.btn_check_update_tab)

        self.btn_open_github_releases = QPushButton("🌐 Открыть страницу релизов на GitHub")
        self.btn_open_github_releases.setMinimumHeight(40)
        self.btn_open_github_releases.clicked.connect(self._open_github_releases_page)
        btns_layout.addWidget(self.btn_open_github_releases)

        btns_layout.addStretch()
        layout.addLayout(btns_layout)

        scroll.setWidget(tab)
        return scroll

    def _default_release_notes_html(self) -> str:
        """Описание текущей версии по умолчанию (до получения ответа с сервера)."""
        return (
            f"<h3 style='margin-top:0; color:#1864ab;'>НейроКрылья v{html.escape(APP_VERSION)}</h3>"
            "<p><b>Основные возможности текущей версии:</b></p>"
            "<ul>"
            "<li>✂ <b>Инструмент «Ножницы», поворот «↺ -90°» и управление списком файлов:</b> "
            "нарезка общих многосемейных сканов (5-10 семей на одном листе) с автопоиском и сеткой, "
            "поворот скана на 90° влево/вправо, 180° и отражение, а также быстрое удаление лишних файлов из левой панели (кнопка 🗑 / Ctrl+W) без удаления с диска.</li>"
            "<li>📊 <b>Графики по эталонам.</b> Видно, сколько крыльев подошло по трём промерам "
            "и как перекрываются диапазоны по методике «Порода по крыльям» v.2.5.</li>"
            "<li><b>Сравнение проб.</b> Отметьте слева два или больше сканов рабочих пчёл одной семьи. "
            "В меню «Инструменты» выберите «Сравнить пробы одной семьи».</li>"
            "<li>🏆 <b>Поиск лучших пчёл семьи:</b> трёхэтапная фильтрация ядра породы (CI → DsA → HI) по алгоритму «Лучшая пчела».</li>"
            "<li>🐝 <b>Режимы спаривания матки:</b> переключатель «Чистопородная / Свободноспаренная (±15%)».</li>"
            "<li>🎯 <b>Точный прицел и навигация:</b> контрастный курсор с открытым центром 25×25 px, постановка точек по Пробелу/Enter и миникарта скана <code>[M]</code>.</li>"
            "<li>🔄 <b>Обновления с GitHub Releases:</b> проверка новых версий при запуске. "
            "Автоматическая установка доступна на Windows.</li>"
            "</ul>"
        )

    def _open_github_releases_page(self):
        """Открыть страницу релизов на GitHub в браузере."""
        url = APP_GITHUB_RELEASES_HTML_URL
        if self._update_info and self._update_info.get("html_url"):
            url = self._update_info["html_url"]
        QDesktopServices.openUrl(QUrl(url))

    @staticmethod
    def _safe_load_update_prefs() -> dict:
        """Безопасно прочитать настройки обновлений из ~/.neurowings_updater.json."""
        try:
            prefs = load_update_prefs()
            return dict(prefs) if isinstance(prefs, dict) else {}
        except Exception:
            return {}

    @staticmethod
    def _safe_save_update_prefs(prefs: dict) -> None:
        """Безопасно сохранить настройки обновлений в ~/.neurowings_updater.json."""
        try:
            save_update_prefs(dict(prefs))
        except Exception:
            pass

    @staticmethod
    def _classify_release_relation(remote_ver: str) -> str:
        """Определить отношение версии к APP_VERSION: 'newer', 'same' или 'older'."""
        ver = str(remote_ver or "").lstrip("vV").strip()
        try:
            rel = str(classify_version_relation(ver, APP_VERSION) or "").lower().strip()
        except Exception:
            rel = ""
        if rel in ("newer", "upgrade", "update"):
            return "newer"
        if rel in ("older", "downgrade", "rollback"):
            return "older"
        if rel in ("same", "current", "equal", "reinstall"):
            return "same"
        try:
            cmp_val = compare_versions(ver, APP_VERSION)
        except Exception:
            cmp_val = 0
        if cmp_val > 0:
            return "newer"
        if cmp_val < 0:
            return "older"
        return "same"

    def _format_release_notes_html(self, rel_info: Optional[dict]) -> str:
        """Сформировать HTML-описание выбранного релиза для области заметок."""
        if not isinstance(rel_info, dict):
            return self._default_release_notes_html()
        remote_ver = str(rel_info.get("version") or APP_VERSION).lstrip("vV")
        pub_date = str(rel_info.get("published_at") or "").strip()
        headline = rel_info.get("headline") or f"НейроКрылья v{remote_ver}"
        raw_notes = rel_info.get("notes")
        if isinstance(raw_notes, str):
            notes = [ln.strip() for ln in raw_notes.splitlines() if ln.strip()]
        elif isinstance(raw_notes, (list, tuple)):
            notes = [str(n).strip() for n in raw_notes if str(n).strip()]
        else:
            notes = []
        html_parts = [f"<h3 style='margin-top:0; color:#1864ab;'>{html.escape(str(headline))}</h3>"]
        if pub_date and pub_date not in ("-", "\u2014", "\u2013"):
            html_parts.append(f"<p style='color:#495057;'><b>Дата релиза:</b> {html.escape(pub_date)}</p>")
        same_bin = str(rel_info.get("same_binary_as") or "").lstrip("vV").strip()
        if same_bin:
            html_parts.append(
                f"<p style='color:#495057;'><b>Примечание:</b> файл программы такой же, как в v{html.escape(same_bin)}.</p>"
            )
        if notes:
            html_parts.append("<p><b>Список изменений:</b></p><ul>")
            for note in notes:
                html_parts.append(f"<li>{html.escape(str(note))}</li>")
            html_parts.append("</ul>")
        elif rel_info.get("body"):
            html_parts.append(f"<pre style='white-space:pre-wrap;'>{html.escape(str(rel_info['body']))}</pre>")
        else:
            html_parts.append(self._default_release_notes_html())
        return "".join(html_parts)

    def _populate_release_selector(self, info: dict):
        """Заполнить список доступных релизов для выбора, отката или переустановки."""
        if not hasattr(self, "combo_update_versions"):
            return
        raw_releases = info.get("available_releases") or ([info] if info.get("download_url") else [])
        releases: List[dict] = []
        info_ver = str(info.get("version") or "").lstrip("vV").strip()
        for idx, raw_rel in enumerate(raw_releases):
            if not isinstance(raw_rel, dict):
                continue
            rel = dict(raw_rel)
            rel_ver = str(rel.get("version") or "").lstrip("vV").strip()
            if idx == 0 and rel_ver == info_ver:
                if not rel.get("notes") and info.get("notes"):
                    info_notes = info.get("notes")
                    rel["notes"] = [info_notes] if isinstance(info_notes, str) else list(info_notes)
                if not rel.get("body") and info.get("body"):
                    rel["body"] = info.get("body")
                if not rel.get("headline") and info.get("headline"):
                    rel["headline"] = info.get("headline")
            releases.append(rel)

        self._available_releases = releases
        self._updating_version_selector = True
        self.combo_update_versions.blockSignals(True)
        try:
            self.combo_update_versions.clear()
            for rel in self._available_releases:
                ver = str(rel.get("version") or "").lstrip("vV").strip()
                pub = str(rel.get("published_at") or "").strip()
                rel_kind = self._classify_release_relation(ver)
                if rel_kind == "newer":
                    status_word = "новая"
                elif rel_kind == "same":
                    status_word = "текущая"
                else:
                    status_word = "откат"
                date_part = f" ({pub})" if pub and pub not in ("-", "\u2014", "\u2013") else ""
                same_bin = str(rel.get("same_binary_as") or "").lstrip("vV").strip()
                same_part = f" (= v{same_bin})" if same_bin else ""
                label = f"v{ver}{date_part} - {status_word}{same_part}"
                self.combo_update_versions.addItem(label, rel)
            if self.combo_update_versions.count() > 0:
                self.combo_update_versions.setCurrentIndex(0)
        finally:
            self.combo_update_versions.blockSignals(False)
            self._updating_version_selector = False

        if self.combo_update_versions.count() > 0:
            self._on_selected_release_changed(0)
        else:
            self._selected_release_info = None
            if hasattr(self, "btn_install_selected_version"):
                self.btn_install_selected_version.setEnabled(False)
                self.btn_install_selected_version.setText("⏪ Установить выбранную версию")
            if hasattr(self, "lbl_selected_version_hint"):
                self.lbl_selected_version_hint.setText(
                    "Список доступных релизов для установки не получен."
                )
                self.lbl_selected_version_hint.setStyleSheet(
                    "color: #495057; font-size: 12px; padding: 2px 0;"
                )
            self.txt_update_notes.setHtml(self._format_release_notes_html(info))

    def _on_selected_release_changed(self, index: int):
        """Обновить кнопку, подсказку и описание при выборе другой версии в списке."""
        if self._updating_version_selector or not hasattr(self, "combo_update_versions"):
            return
        rel = self.combo_update_versions.itemData(index) if 0 <= index < self.combo_update_versions.count() else None
        if not isinstance(rel, dict):
            self._selected_release_info = None
            if hasattr(self, "btn_install_selected_version"):
                self.btn_install_selected_version.setEnabled(False)
                self.btn_install_selected_version.setText("⏪ Установить выбранную версию")
            return

        self._selected_release_info = rel
        ver = str(rel.get("version") or APP_VERSION).lstrip("vV").strip()
        if sys.platform != "win32":
            self.lbl_selected_version_hint.setText(f"Описание релиза v{ver}.")
            self.txt_update_notes.setHtml(self._format_release_notes_html(rel))
            return
        rel_kind = self._classify_release_relation(ver)
        dl_url = str(rel.get("download_url") or "").strip()
        download_running = bool(self._update_download_worker and self._update_download_worker.isRunning())

        if rel_kind == "same":
            btn_text = f"🔄 Переустановить v{ver}"
        elif rel_kind == "newer":
            btn_text = f"⬆ Установить v{ver}"
        else:
            btn_text = f"⏪ Откатиться на v{ver}"

        if hasattr(self, "btn_install_selected_version"):
            self.btn_install_selected_version.setText(btn_text)
            self.btn_install_selected_version.setEnabled(bool(dl_url) and not download_running)

        hint_parts: List[str] = []
        if not dl_url:
            hint_parts.append("Для этой версии нет прямой ссылки на .exe для автоматической установки.")
        else:
            asset_size = int(rel.get("asset_size") or 0)
            size_part = f" ({asset_size / 1024 / 1024:.0f} МБ)" if asset_size > 0 else ""
            hint_parts.append(f"Версия v{ver}{size_part}. {self._update_file_hint(ver)}")

        same_bin = str(rel.get("same_binary_as") or "").lstrip("vV").strip()
        if same_bin:
            hint_parts.append(f"Файл программы совпадает с v{same_bin}.")

        try:
            is_legacy = compare_versions(ver, "2.2.0") < 0
        except Exception:
            is_legacy = False
        if is_legacy:
            hint_parts.append(
                "Внимание: в версиях ниже v2.2.0 нет встроенного обновления из GitHub - для возврата запустите сохранённую программу или скачайте её с GitHub."
            )

        if hasattr(self, "lbl_selected_version_hint"):
            if is_legacy and len(hint_parts) > 1:
                hint_text = " ".join(hint_parts[:-1]) + "\n" + hint_parts[-1]
            else:
                hint_text = " ".join(hint_parts)
            self.lbl_selected_version_hint.setText(hint_text)
            if is_legacy:
                self.lbl_selected_version_hint.setStyleSheet(
                    "background-color: #fff3cd; color: #664d03; border: 1px solid #ffecb5; "
                    "border-radius: 6px; padding: 6px 10px; font-size: 12px; font-weight: 500;"
                )
            elif same_bin:
                self.lbl_selected_version_hint.setStyleSheet(
                    "background-color: #e7f5ff; color: #1864ab; border: 1px solid #a5d8ff; "
                    "border-radius: 6px; padding: 6px 10px; font-size: 12px;"
                )
            else:
                self.lbl_selected_version_hint.setStyleSheet(
                    "color: #495057; font-size: 12px; padding: 2px 0;"
                )
            self.lbl_selected_version_hint.adjustSize()

        self.txt_update_notes.setHtml(self._format_release_notes_html(rel))

    def _on_ignore_latest_toggled(self, checked: bool):
        """Сохранить или сбросить игнорирование авто-напоминаний о последней версии."""
        if self._updating_version_selector:
            return
        prefs = self._safe_load_update_prefs()
        latest_ver = str(
            self._latest_remote_version
            or (self._update_info.get("version") if self._update_info else "")
            or ""
        ).lstrip("vV").strip()
        tab_idx = self.tab_widget.indexOf(self.update_tab) if hasattr(self, "update_tab") else -1
        if checked:
            if latest_ver:
                prefs["ignored_version"] = latest_ver
            self._safe_save_update_prefs(prefs)
            self._hide_update_banner()
            if tab_idx >= 0:
                self.tab_widget.setTabText(tab_idx, "🔄 Обновление")
        else:
            prefs["ignored_version"] = ""
            self._safe_save_update_prefs(prefs)
            if self._update_info and self._update_info.get("update_available") and tab_idx >= 0:
                self.tab_widget.setTabText(tab_idx, "🔄 Обновление 🔴")

    def _copy_current_exe(self):
        if not (sys.platform == "win32" and getattr(sys, "frozen", False)):
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            path = copy_versioned_exe(Path(sys.executable), APP_VERSION)
        except (OSError, RuntimeError) as exc:
            QMessageBox.warning(self, "Копия программы", f"Не удалось создать копию.\n{exc}")
            return
        finally:
            QApplication.restoreOverrideCursor()
        self.btn_copy_versioned_exe.setEnabled(False)
        QMessageBox.information(
            self, "Копия программы",
            f"Копия готова. Для следующего запуска откройте файл\n{path}\n\n"
            "Прежний файл и ярлык остались на месте. Для копии можно создать новый ярлык.",
        )

    @staticmethod
    def _update_file_hint(version: str) -> str:
        if not getattr(sys, "frozen", False):
            return "Для установки откройте скачанный файл вручную."
        current = Path(sys.executable)
        target = resolve_updated_exe_path(current, version)
        if target != current:
            return (f"Рядом с программой появится {target.name}. "
                    "Прежний файл сохранится. Старый ярлык откроет прежнюю версию. "
                    "Для новой версии создайте ярлык на новый файл.")
        return (f"Программа заменит {current.name} с резервной копией .previous. "
                "Ярлык останется рабочим.")

    def _install_selected_release(self):
        """Подтвердить и запустить установку выбранной версии (откат, переустановка или обновление)."""
        if sys.platform != "win32":
            self._open_github_releases_page()
            return
        rel = self._selected_release_info
        if not rel or not str(rel.get("download_url") or "").strip():
            QMessageBox.warning(
                self,
                "Выбор версии",
                "Для выбранной версии не указана ссылка на скачивание .exe.",
            )
            return

        ver = str(rel.get("version") or "").lstrip("vV").strip()
        rel_kind = self._classify_release_relation(ver)
        if rel_kind == "older":
            title = "Откат версии"
            action_text = f"откатиться с v{APP_VERSION} на версию v{ver}"
        elif rel_kind == "same":
            title = "Переустановка версии"
            action_text = f"переустановить текущую версию v{ver}"
        else:
            title = "Установка обновления"
            action_text = f"установить новую версию v{ver} (вместо v{APP_VERSION})"

        lines = [
            f"Вы действительно хотите {action_text}?",
            "",
            self._update_file_hint(ver),
            "После установки программа перезапустится. Ваши снимки и разметка сохранятся.",
        ]

        same_bin = str(rel.get("same_binary_as") or "").lstrip("vV").strip()
        if same_bin:
            lines.append("")
            lines.append(f"Примечание: файл программы такой же, как в v{same_bin}.")

        try:
            is_legacy = compare_versions(ver, "2.2.0") < 0
        except Exception:
            is_legacy = False
        if is_legacy:
            lines.append("")
            lines.append(
                "Внимание: в версиях ниже 2.2.0 (v2.1.0, v2.0.4) ещё нет встроенного обновления из GitHub, "
                "поэтому для возврата запустите сохранённую программу или скачайте её с GitHub."
            )

        reply = QMessageBox.question(
            self,
            title,
            "\n".join(lines),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        if reply == QMessageBox.Yes:
            self._start_update_download(rel)

    @staticmethod
    def _local_version_status(remote_ver: str) -> str:
        if compare_versions(APP_VERSION, remote_ver) > 0:
            return f"Ваша версия v{APP_VERSION} новее опубликованной v{remote_ver}."
        return f"У вас последняя версия v{APP_VERSION}."

    def _refresh_update_tab_ui(self, info: Optional[dict]):
        """Обновить содержимое вкладки «🔄 Обновление» по данным ответа сервера."""
        if not hasattr(self, "update_tab") or self.update_tab is None:
            return

        if not info:
            return

        remote_ver = str(info.get("version") or APP_VERSION).lstrip("vV")
        self._latest_remote_version = remote_ver
        pub_date = info.get("published_at") or "-"
        source_label = (
            f"GitHub Releases (<code>{html.escape(APP_GITHUB_REPO)}</code>)"
            if info.get("source") == "github"
            else "Сервер обновлений НейроКрылья"
        )
        self.lbl_update_source_date.setText(
            f"<b>Дата публикации:</b> {html.escape(pub_date)} &nbsp;|&nbsp; "
            f"<b>Источник:</b> {source_label}"
        )

        if info.get("update_available"):
            self.lbl_update_latest_ver.setText(
                f"<b>Последняя доступная версия на GitHub:</b> "
                f"<span style='color:#d9480f; font-weight:bold;'>🔥 Доступна новая версия v{html.escape(remote_ver)}!</span>"
            )
            self.btn_install_update.setEnabled(sys.platform == "win32")
            self.btn_install_update.setText(f"⬇ Скачать и установить v{remote_ver}")
            self.btn_install_update.setToolTip(f"Скачать и установить обновление v{remote_ver}")
        else:
            self.lbl_update_latest_ver.setText(
                f"<b>Последняя опубликованная версия v{html.escape(remote_ver)}.</b> "
                + self._local_version_status(remote_ver)
            )
            self.btn_install_update.setEnabled(False)
            self.btn_install_update.setText("⬇ Скачать и установить обновление")
            self.btn_install_update.setToolTip(self._local_version_status(remote_ver))

        if hasattr(self, "chk_ignore_latest_update"):
            prefs = self._safe_load_update_prefs()
            ignored_ver = str(prefs.get("ignored_version") or "").lstrip("vV").strip()
            self._updating_version_selector = True
            self.chk_ignore_latest_update.blockSignals(True)
            try:
                self.chk_ignore_latest_update.setChecked(
                    bool(ignored_ver and remote_ver and ignored_ver == remote_ver)
                )
            finally:
                self.chk_ignore_latest_update.blockSignals(False)
                self._updating_version_selector = False

        self._populate_release_selector(info)

    def _auto_check_for_updates(self):
        if os.environ.get("QT_QPA_PLATFORM") != "offscreen":
            self._check_for_updates(manual=False)

    def _check_for_updates(self, manual: bool = False):
        if self._closing:
            return
        if self._update_check_worker and self._update_check_worker.isRunning():
            if manual:
                self.statusBar().showMessage("Проверка обновлений уже выполняется.", 3000)
            return

        if hasattr(self, "btn_check_update_tab"):
            self.btn_check_update_tab.setEnabled(False)
            self.btn_check_update_tab.setText("⏳ Проверка обновлений...")

        self._update_check_worker = UpdateCheckWorker(APP_GITHUB_RELEASES_API_URL, APP_VERSION)
        self._update_check_worker.completed.connect(
            lambda info: self._on_update_check_finished(info, manual)
        )
        self._update_check_worker.error.connect(
            lambda message: self._on_update_check_error(message, manual)
        )
        self._update_check_worker.finished.connect(self._retire_update_worker)
        self._update_check_worker.start()

        if manual:
            self.statusBar().showMessage("Проверяю обновления на GitHub Releases...", 3000)

    def _on_update_check_finished(self, info: dict, manual: bool = False):
        if self._closing:
            return
        if hasattr(self, "btn_check_update_tab"):
            self.btn_check_update_tab.setEnabled(True)
            self.btn_check_update_tab.setText("🔍 Проверить наличие обновлений")

        remote_ver = str(info.get("version") or APP_VERSION).lstrip("vV").strip()
        self._latest_remote_version = remote_ver
        self._update_info = info if info.get("update_available") else None
        self._refresh_update_tab_ui(info)

        prefs = self._safe_load_update_prefs()
        ignored_ver = str(prefs.get("ignored_version") or "").lstrip("vV").strip()
        is_ignored_auto = bool(not manual and ignored_ver and remote_ver and ignored_ver == remote_ver)

        tab_idx = self.tab_widget.indexOf(self.update_tab) if hasattr(self, "update_tab") else -1
        if info.get("update_available"):
            if is_ignored_auto:
                if tab_idx >= 0:
                    self.tab_widget.setTabText(tab_idx, "🔄 Обновление")
                self._hide_update_banner()
            else:
                if tab_idx >= 0:
                    self.tab_widget.setTabText(tab_idx, "🔄 Обновление 🔴")
                self._show_update_banner(info)
                self.statusBar().showMessage(
                    f"Доступно обновление v{remote_ver} (у вас v{APP_VERSION}).",
                    6000,
                )
                if sys.platform == "win32" and (
                    manual or (os.environ.get("QT_QPA_PLATFORM") != "offscreen" and self.isVisible())
                ):
                    self._prompt_update(info)
        else:
            if tab_idx >= 0:
                self.tab_widget.setTabText(tab_idx, "🔄 Обновление")
            self._hide_update_banner()
            if manual:
                QMessageBox.information(
                    self,
                    "Обновление",
                    self._local_version_status(remote_ver),
                )
            else:
                self.statusBar().showMessage(self._local_version_status(remote_ver), 3000)

    def _on_update_check_error(self, message: str, manual: bool):
        if self._closing:
            return
        if hasattr(self, "btn_check_update_tab"):
            self.btn_check_update_tab.setEnabled(True)
            self.btn_check_update_tab.setText("🔍 Проверить наличие обновлений")
        if manual:
            QMessageBox.warning(
                self,
                "Обновление",
                f"Не удалось проверить обновления.\n\n{message}",
            )
        else:
            self.statusBar().showMessage("Не удалось проверить обновления.", 3000)

    def _show_update_banner(self, info: dict):
        published_at = f", опубликовано {info['published_at']}" if info.get("published_at") else ""
        button = "Обновить" if sys.platform == "win32" else "Релизы на GitHub"
        self.btn_update_banner.setText(button)
        self.lbl_update_banner.setText(
            f"🔥 Доступна новая версия v{info['version']} (у вас v{APP_VERSION}{published_at}). "
            f"Нажмите «{button}» или откройте вкладку «🔄 Обновление 🔴»."
        )
        self.update_banner.setVisible(True)

    def _hide_update_banner(self):
        self.update_banner.setVisible(False)

    def _start_pending_update(self):
        if self._update_info:
            self._start_update_download(self._update_info)

    def _prompt_update(self, info: dict):
        ver = str(info.get("version") or "").lstrip("vV")
        parts = [f"Появилась новая версия v{ver} (у вас установлена v{APP_VERSION})!"]
        if info.get("published_at"):
            parts.append(f"Дата публикации: {info['published_at']}")
        if info.get("headline"):
            parts.append("")
            parts.append(info["headline"])
        if info.get("notes"):
            parts.append("")
            parts.append("Что изменилось:")
            parts.extend(f"• {note}" for note in info["notes"][:12])
        parts.append("")
        parts.append(
            "Обновить программу сейчас?\n"
            "(Если нажать «Нет», вы сможете обновиться в любой момент во вкладке «🔄 Обновление»)"
        )

        reply = QMessageBox.question(
            self,
            "Доступно обновление",
            "\n".join(parts),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        if reply == QMessageBox.Yes:
            self._start_update_download(info)

    def _begin_update_download(self, info: dict):
        """Обратная совместимость: делегирует загрузку в _start_update_download."""
        self._start_update_download(info)

    def _start_update_download(self, info: dict):
        if self._closing:
            return
        if sys.platform != "win32":
            self._open_github_releases_page()
            return
        download_url = str(info.get("download_url") or "").strip()
        if not download_url:
            QMessageBox.warning(
                self,
                "Обновление",
                "Для этой версии не указана ссылка на скачивание.",
            )
            return

        if not getattr(sys, "frozen", False):
            QDesktopServices.openUrl(QUrl(download_url))
            QMessageBox.information(
                self,
                "Обновление",
                "Автоматическая замена .exe работает в установленной Windows-версии.\n"
                "Ссылка на загрузку выбранной версии открыта в браузере.",
            )
            return

        if not is_direct_download_url(download_url):
            QDesktopServices.openUrl(QUrl(download_url))
            QMessageBox.information(
                self,
                "Обновление",
                "Для этой версии доступна страница загрузки на GitHub. Она открыта в браузере.",
            )
            return

        if self._update_download_worker and self._update_download_worker.isRunning():
            QMessageBox.information(
                self,
                "Обновление",
                "Скачивание обновления уже выполняется.",
            )
            return

        ver = str(info.get("version") or "").lstrip("vV").strip()
        try:
            download_dir = Path(tempfile.mkdtemp(prefix="neurowings-update-"))
        except OSError as exc:
            self._on_update_download_error(str(exc))
            return
        destination = download_dir / resolve_updated_exe_path(Path(sys.executable), ver).name

        if hasattr(self, "update_tab_progress_box"):
            self.update_tab_progress_box.setVisible(True)
            self.update_tab_progress_bar.setRange(0, 0)
            ver_suffix = f" v{ver}" if ver else ""
            self.lbl_update_progress_status.setText(f"Скачивание версии{ver_suffix} с GitHub Releases...")
            self.btn_install_update.setEnabled(False)
            if hasattr(self, "btn_install_selected_version"):
                self.btn_install_selected_version.setEnabled(False)

        self._update_progress_dialog = QProgressDialog("Скачивание обновления...", None, 0, 0, self)
        self._update_progress_dialog.setWindowTitle("Обновление")
        self._update_progress_dialog.setCancelButton(None)
        self._update_progress_dialog.setWindowModality(Qt.WindowModal)
        self._update_progress_dialog.show()

        self._update_download_worker = UpdateDownloadWorker(info, destination)
        self._update_download_worker.progress.connect(self._on_update_download_progress)
        self._update_download_worker.completed.connect(
            lambda path_str: self._on_update_download_finished(path_str, info)
        )
        self._update_download_worker.error.connect(self._on_update_download_error)
        self._update_download_worker.finished.connect(self._retire_update_worker)
        self._update_download_worker.start()

    def _on_update_download_progress(self, current: int, total: int):
        if self._closing:
            return
        if hasattr(self, "update_tab_progress_box"):
            self.update_tab_progress_box.setVisible(True)
            if total > 0:
                pct = int(min(100, round(current * 100.0 / total)))
                self.update_tab_progress_bar.setRange(0, 100)
                self.update_tab_progress_bar.setValue(pct)
                self.lbl_update_progress_status.setText(
                    f"Скачивание обновления: {current / 1024 / 1024:.1f} / {total / 1024 / 1024:.1f} МБ ({pct}%)"
                )
            else:
                self.update_tab_progress_bar.setRange(0, 0)
                self.lbl_update_progress_status.setText(
                    f"Скачивание обновления: {current / 1024 / 1024:.1f} МБ..."
                )

        if not self._update_progress_dialog:
            return

        if total > 0:
            self._update_progress_dialog.setRange(0, total)
            self._update_progress_dialog.setValue(current)
            self._update_progress_dialog.setLabelText(
                f"Скачивание обновления... {current / 1024 / 1024:.1f} / {total / 1024 / 1024:.1f} МБ"
            )
        else:
            self._update_progress_dialog.setRange(0, 0)

    def _on_update_download_finished(self, path_str: str, info: dict):
        if self._closing:
            return
        if self._update_progress_dialog:
            self._update_progress_dialog.close()
            self._update_progress_dialog = None

        if hasattr(self, "update_tab_progress_box"):
            self.update_tab_progress_bar.setRange(0, 100)
            self.update_tab_progress_bar.setValue(100)
            self.lbl_update_progress_status.setText("Загрузка завершена (100%). Готово к установке!")
            self.btn_install_update.setEnabled(bool(self._update_info and self._update_info.get("update_available")))
            if hasattr(self, "btn_install_selected_version"):
                has_sel_url = bool(
                    self._selected_release_info
                    and str(self._selected_release_info.get("download_url") or "").strip()
                )
                self.btn_install_selected_version.setEnabled(has_sel_url)

        downloaded_path = Path(path_str)
        target_version = str(info.get("version") or "")
        ver = target_version.strip().lstrip("vV").strip()
        confirmed_target = resolve_updated_exe_path(Path(sys.executable), ver)

        reply = QMessageBox.question(
            self,
            "Версия скачана",
            f"Версия v{ver} успешно скачана.\n\n"
            "Программа закроется, установит обновление и запустится снова.\n"
            f"{self._update_file_hint(ver)}\n\n"
            "Применить установку сейчас?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        if reply == QMessageBox.Yes:
            self._install_download(downloaded_path, confirmed_target)
        elif hasattr(self, "lbl_update_progress_status"):
            self.lbl_update_progress_status.setText(f"Установка отложена. Файл сохранён в {downloaded_path}")

    def _on_update_download_error(self, message: str):
        if self._closing:
            return
        if self._update_progress_dialog:
            self._update_progress_dialog.close()
            self._update_progress_dialog = None

        if hasattr(self, "update_tab_progress_box"):
            self.update_tab_progress_box.setVisible(False)
            if self._update_info and self._update_info.get("update_available"):
                self.btn_install_update.setEnabled(True)
            if hasattr(self, "btn_install_selected_version"):
                has_sel_url = bool(
                    self._selected_release_info
                    and str(self._selected_release_info.get("download_url") or "").strip()
                )
                self.btn_install_selected_version.setEnabled(has_sel_url)

        QMessageBox.warning(
            self,
            "Обновление",
            f"Не удалось скачать обновление.\n\n{message}",
        )

    def _retire_update_worker(self):
        worker = self.sender()
        if worker is self._update_check_worker:
            self._update_check_worker = None
        if worker is self._update_download_worker:
            self._update_download_worker = None
        if self._update_shutdown_pending and not self._update_workers_running():
            self._update_shutdown_pending = False
            self.close()

    def _update_workers_running(self):
        return any(
            worker is not None and worker.isRunning()
            for worker in (self._update_check_worker, self._update_download_worker)
        )

    def _install_download(self, downloaded_path: Path, target_exe: Path):
        if self._closing:
            return
        if not self._confirm_close():
            return

        try:
            current_exe = Path(sys.executable)
            current_path = os.path.normcase(os.path.normpath(current_exe))
            target_path = os.path.normcase(os.path.normpath(target_exe))
            old_exe = current_exe if target_path != current_path else None
            script_path = create_windows_update_script(
                downloaded_path, target_exe, os.getpid(),
                parent_pid_to_wait=os.getppid(), old_exe_to_keep=old_exe,
            )
            launch_windows_update_script(script_path, target_exe)
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Обновление",
                f"Не удалось запустить установку обновления.\n\n{exc}",
            )
            return

        self._skip_unsaved_prompt = True
        if self.close():
            app_inst = QApplication.instance()
            if app_inst is not None:
                app_inst.quit()

    def _confirm_close(self) -> bool:
        """Подтвердить выход, если есть несохраненные данные."""
        if not self.isVisible() or os.environ.get("QT_QPA_PLATFORM") == "offscreen":
            return True
        modified = [d for d in self.images.values() if d.is_modified]
        if not modified:
            return True

        reply = QMessageBox.question(
            self,
            "Сохранить разметку?",
            f"Несохранённая разметка есть у {len(modified)} файлов. "
            "Записать точки в .tps? Исходные фотографии не изменятся.",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel
        )

        if reply == QMessageBox.Save:
            return all(self._save_tps(image) for image in modified)
        return reply == QMessageBox.Discard

    def _show_about(self):
        """О программе"""
        dialog = QDialog(self)
        dialog.setWindowTitle("О программе")
        dialog.resize(560, 290)

        layout = QVBoxLayout(dialog)

        current_update = "обновления будут проверяться с сервера"
        if self._update_info:
            current_update = f"доступна версия {html.escape(self._update_info['version'])}"

        label = QLabel(
            f"<h2>{html.escape(APP_NAME)} v{html.escape(APP_VERSION)}</h2>"
            f"<p>Автоматическое определение породы пчёл по крыльям, ИИ-расшифровка и создание PDF-паспорта семьи</p>"
            f"<p><b>Автор:</b> {html.escape(APP_AUTHOR)}</p>"
            f"<p><b>MAX:</b> <a href='{html.escape(APP_MAX_URL)}'>{html.escape(APP_MAX_URL)}</a></p>"
            f"<p><b>Telegram:</b> <a href='{html.escape(APP_TELEGRAM_URL)}'>"
            f"{html.escape(APP_TELEGRAM_LABEL)}</a></p>"
            f"<p><b>Статус обновлений:</b> {current_update}</p>"
        )
        label.setWordWrap(True)
        label.setTextFormat(Qt.RichText)
        label.setTextInteractionFlags(Qt.TextBrowserInteraction)
        label.setOpenExternalLinks(True)
        layout.addWidget(label)

        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        btn_check_update = QPushButton("Проверить обновление")
        btn_check_update.clicked.connect(dialog.accept)
        btn_check_update.clicked.connect(lambda: self._check_for_updates(manual=True))
        buttons.addButton(btn_check_update, QDialogButtonBox.ActionRole)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)

        dialog.exec_()

    def closeEvent(self, event):
        """Закрытие окна с безопасным таймаутом ожидания фоновых потоков"""
        if self._closing or self._skip_unsaved_prompt or self._confirm_close():
            self._close_retry_scheduled = False
            if not self._closing:
                self._closing = True
                for worker in (self.worker, self.split_worker):
                    if worker is not None:
                        self._disconnect_scan_worker(worker)
                        if worker.isRunning():
                            worker.stop()
                for worker in (self._update_check_worker, self._update_download_worker):
                    if worker is None:
                        continue
                    worker.requestInterruption()
                    for signal in (worker.completed, worker.error, getattr(worker, "progress", None)):
                        if signal is not None:
                            try:
                                signal.disconnect()
                            except TypeError:
                                pass
                if self._update_progress_dialog:
                    self._update_progress_dialog.close()
                    self._update_progress_dialog = None
            if self._update_workers_running():
                self._update_shutdown_pending = True
                self.statusBar().showMessage("Останавливаю фоновое обновление...")
                event.ignore()
                return

            interp_w = getattr(self, "interpretation_widget", None)
            global_interp_w = getattr(self, "global_interpretation_widget", None)
            ai_workers = []
            for w in (interp_w, global_interp_w):
                if w is None:
                    continue
                for timer_attr in ("_auto_ai_timer", "_auto_timer", "_debounce_timer", "_llm_timer"):
                    t = getattr(w, timer_attr, None)
                    if t is not None and hasattr(t, "stop"):
                        try:
                            t.stop()
                        except Exception:
                            pass
                req = getattr(w, "_request", None)
                if req is not None:
                    ai_workers.append(req)
                for retired_req in list(getattr(w, "_retired_requests", []) or []):
                    if retired_req is not None:
                        ai_workers.append(retired_req)
                if hasattr(w, "_cancel_active_request") and callable(w._cancel_active_request):
                    try:
                        w._cancel_active_request()
                    except Exception:
                        pass
                if hasattr(w, "stop_llm") and callable(w.stop_llm):
                    try:
                        w.stop_llm()
                    except Exception:
                        pass
            for test_w in list(getattr(self, "_ai_test_workers", []) or []):
                if test_w is not None:
                    ai_workers.append(test_w)

            ai_worker_ids = {id(w) for w in ai_workers if w is not None}
            seen_workers = set()
            for worker in (
                *ai_workers,
                self.worker,
                self.split_worker,
                *self.findChildren(QThread),
            ):
                if worker and id(worker) not in seen_workers:
                    seen_workers.add(id(worker))
                    if worker is self.worker or worker is self.split_worker:
                        if not worker.wait(250):
                            self.statusBar().showMessage("Останавливаю обработку сканов...")
                            event.ignore()
                            if not self._close_retry_scheduled:
                                self._close_retry_scheduled = True
                                QTimer.singleShot(100, self.close)
                            return
                        continue
                    is_ai_worker = (
                        id(worker) in ai_worker_ids
                        or type(worker).__name__ in ("InterpretationRequest", "_AIConnectionTestWorker")
                    )
                    if worker.isRunning():
                        if hasattr(worker, "stop"):
                            try:
                                worker.stop()
                            except Exception:
                                pass
                        if is_ai_worker:
                            try:
                                worker.requestInterruption()
                            except Exception:
                                pass
                            if not worker.wait(250) and worker.isRunning():
                                try:
                                    worker.setParent(None)
                                except Exception:
                                    pass
                                _DETACHED_AI_THREADS.append(worker)
                                try:
                                    worker.finished.connect(
                                        lambda w=worker: _DETACHED_AI_THREADS.remove(w)
                                        if w in _DETACHED_AI_THREADS else None
                                    )
                                except Exception:
                                    pass
                        else:
                            worker.requestInterruption()
                            if not worker.wait(250):
                                event.ignore()
                                if not self._close_retry_scheduled:
                                    self._close_retry_scheduled = True
                                    QTimer.singleShot(100, self.close)
                                return
            self.worker = self.split_worker = None
            if self.apiary_db_widget is not None:
                self.apiary_db_widget.db.close()
            event.accept()
            return
        event.ignore()
