#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NeuroWings - Виджеты экспертной интерпретации данных (адаптивные для всех пород пчёл, v2.5.0).

Поддерживают:
- Подробный встроенный (офлайн) разбор простым человеческим языком.
- Автоматическую фоновую ИИ-расшифровку (с дебаунсом, кэшем, фолбэком моделей и офлайн-режимом).
- Сводный разбор по всей пасеке (GlobalInterpretationWidget).
"""

import html
import inspect
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PyQt5.QtCore import QThread, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..core.sample_stats import OVERLAP_NOTE, SAMPLING_NOTE, sample_match
from ..core.ai_interpreter import (
    DEFAULT_AI_BASE_URL,
    DEFAULT_AI_FALLBACK_MODEL,
    DEFAULT_AI_PRIMARY_MODEL,
    build_apiary_ai_payload,
    build_colony_ai_payload,
    build_offline_human_explanation,
    render_ai_markdown_to_html,
    request_ai_interpretation,
)
from ..core.colony_analysis import (
    BREED_SCORE_MODE_EXCEL,
    BREED_SCORE_MODE_THRESHOLD_90,
    ColonyAnalysisService,
    MIN_ADVICE_WINGS, MIN_FAMILY_WINGS,
    normalize_breed_score_mode,
    analyze_colony,
)
from ..core.constants import BREEDS, BREED_NAMES_RU, format_breed_ru
from ..core.data_models import ImageData
from ..core.drone_analysis import DRONE_BREED_STANDARDS, analyze_drone_colony
from ..core.pdf_passport import generate_pdf_passport
from .dialogs import install_russian_dialog_buttons
from .sample_analysis import prepare_passport_sample


def _plural_ru(n: int, form1: str, form2: str, form5: str) -> str:
    """Склонение существительного после числа в русском языке."""
    n_abs = abs(int(n))
    mod100 = n_abs % 100
    mod10 = n_abs % 10
    if 11 <= mod100 <= 14:
        word = form5
    elif mod10 == 1:
        word = form1
    elif 2 <= mod10 <= 4:
        word = form2
    else:
        word = form5
    return f"{n} {word}"


def _plural_scans(n: int) -> str:
    """Склонение слова «скан» (1 скан, 2-4 скана, 5-20 сканов)."""
    return _plural_ru(n, "скан", "скана", "сканов")


def _plural_files(n: int) -> str:
    """Склонение слова «файл» (1 файл, 2-4 файла, 5-20 файлов)."""
    return _plural_ru(n, "файл", "файла", "файлов")


def _plural_colonies(n: int) -> str:
    """Склонение слова «семья» (1 семья, 2-4 семьи, 5-20 семей)."""
    return _plural_ru(n, "семья", "семьи", "семей")


def _plural_wings(n: int) -> str:
    """Склонение слова «крыло» (1 крыло, 2-4 крыла, 5-20 крыльев)."""
    return _plural_ru(n, "крыло", "крыла", "крыльев")


def _sanitize_filename(name: str, fallback: str = "Паспорт_пчелосемьи") -> str:
    """Очистить строку для безопасного использования в имени файла."""
    cleaned = re.sub(r'[\\/:*?"<>|\r\n\t]+', "_", (name or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    return cleaned or fallback


def _extract_source_paths(meta: Optional[dict]) -> List[Path]:
    """Извлечь список путей исходных файлов из aggregate_meta."""
    if not isinstance(meta, dict):
        return []
    raw_paths = (
        meta.get("source_paths")
        or meta.get("source_files")
        or meta.get("files")
        or meta.get("paths")
        or []
    )
    paths = [Path(p) for p in raw_paths if p]
    if paths:
        return paths
    wing_sources = meta.get("wing_sources") or []
    seen = []
    seen_set = set()
    for src in wing_sources:
        if not src:
            continue
        p_str = str(src[0])
        if p_str not in seen_set:
            seen_set.add(p_str)
            seen.append(Path(p_str))
    return seen


def _format_source_files_preview(source_paths: List[Path], limit: int = 5) -> str:
    """Компактный список имён объединённых файлов."""
    names = [p.name for p in source_paths]
    if len(names) <= limit:
        return ", ".join(names)
    return ", ".join(names[:limit]) + "..."


def _call_generate_pdf_passport(
    data,
    path,
    sample_name,
    target_breed,
    analysis_result,
    subtitle: Optional[str] = None,
    queen_number: Optional[str] = None,
    tergite_color: Optional[str] = None,
    p4_style: Optional[str] = None,
    apiary: str = "",
    notes: str = "",
    comb_age: str = "",
):
    """Передать данные семьи в PDF-паспорт."""
    kwargs = {
        "sample_name": sample_name,
        "target_breed": target_breed,
        "analysis_result": analysis_result,
    }
    try:
        params = inspect.signature(generate_pdf_passport).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        params = {}
        has_var_kw = True
    extensions = {
        "caste": getattr(analysis_result, "caste", getattr(data, "caste", "worker")),
        "scutum_width_mm": getattr(data, "scutum_width_mm", None),
    }
    if getattr(analysis_result, "drone_result", None) is not None:
        extensions["drone_summary"] = analysis_result.drone_result
    if getattr(analysis_result, "multivariate_result", None) is not None:
        extensions["multivariate_summary"] = analysis_result.multivariate_result
    kwargs.update({k: v for k, v in extensions.items() if has_var_kw or k in params})
    if subtitle and (has_var_kw or "subtitle" in params):
        kwargs["subtitle"] = subtitle
    if queen_number and (has_var_kw or "queen_number" in params):
        kwargs["queen_number"] = queen_number
    if tergite_color and (has_var_kw or "tergite_color" in params):
        kwargs["tergite_color"] = tergite_color
    if p4_style and (has_var_kw or "p4_style" in params):
        kwargs["p4_style"] = p4_style
    if apiary and (has_var_kw or "apiary" in params):
        kwargs["apiary"] = apiary
    if notes and (has_var_kw or "notes" in params):
        kwargs["notes"] = notes
    if comb_age and (has_var_kw or "comb_age" in params):
        kwargs["comb_age"] = comb_age
    return generate_pdf_passport(data, path, **kwargs)


def _is_auto_ai_blocked() -> bool:
    """Запретить автоматические сетевые ИИ-запросы в офскрин-тестах и при явном флаге."""
    if os.environ.get("NEUROWINGS_DISABLE_AUTO_AI") == "1":
        return True
    if os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen":
        return True
    return False


def _format_ai_model_badge(
    res: Dict[str, Any],
    primary_model: str = "",
    fallback_model: str = "",
) -> str:
    """Собрать компактный бейдж модели и статуса кэша для карточки ИИ."""
    model_name = str(
        res.get("model")
        or res.get("model_used")
        or res.get("used_model")
        or primary_model
        or DEFAULT_AI_PRIMARY_MODEL
    ).strip()
    is_fallback = bool(
        res.get("used_fallback")
        or res.get("is_fallback")
        or res.get("fallback_used")
        or str(res.get("tier") or "").strip().lower() == "fallback"
        or (
            fallback_model
            and model_name == fallback_model
            and primary_model
            and model_name != primary_model
        )
    )
    is_cached = bool(res.get("cached") or res.get("from_cache"))
    display_model = model_name.split("/")[-1] if "/" in model_name else model_name
    role_label = "Резерв" if is_fallback else "Флагман"
    parts = [f"{role_label}: {display_model}"] if display_model else [role_label]
    if is_cached:
        parts.append("из кэша")
    return " · ".join(parts)


class InterpretationRequest(QThread):
    """Фоновый поток запроса к ИИ-эксперту с безопасной отменой."""

    result_ready = pyqtSignal(dict)
    result = pyqtSignal(str)  # обратная совместимость

    def __init__(
        self,
        payload: dict,
        *,
        kind: str = "colony",
        api_key: str = "",
        base_url: str = "",
        primary_model: str = "",
        fallback_model: str = "",
        custom_client=None,
        force_refresh: bool = False,
        request_id: int = 0,
        parent=None,
    ):
        super().__init__(parent)
        self.payload = payload
        self.kind = kind or "colony"
        self.api_key = api_key or ""
        self.base_url = (base_url or "").strip() or DEFAULT_AI_BASE_URL
        self.primary_model = (primary_model or "").strip() or DEFAULT_AI_PRIMARY_MODEL
        self.fallback_model = (fallback_model or "").strip() or DEFAULT_AI_FALLBACK_MODEL
        self.custom_client = custom_client
        self.force_refresh = bool(force_refresh)
        self.request_id = int(request_id)
        self._cancelled = False

    def stop(self):
        """Пометить запрос как отменённый, чтобы устаревший ответ не отрисовывался."""
        self._cancelled = True

    def is_cancelled(self) -> bool:
        return bool(self._cancelled)

    def run(self):
        if self._cancelled:
            return
        try:
            params = inspect.signature(request_ai_interpretation).parameters
            supports_quota = "enforce_quota" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            res = request_ai_interpretation(
                self.payload,
                kind=self.kind,
                api_key=self.api_key,
                base_url=self.base_url,
                primary_model=self.primary_model,
                fallback_model=self.fallback_model,
                custom_client=self.custom_client,
                force_refresh=self.force_refresh,
                **({"enforce_quota": True} if supports_quota else {}),
            )
            if not isinstance(res, dict):
                res = {"ok": True, "text": str(res or "")}
        except Exception as exc:
            res = {
                "ok": False,
                "offline": False,
                "text": "",
                "error": str(exc),
                "error_ru": f"Не удалось получить ответ от ИИ-эксперта: {exc}",
            }

        if self._cancelled:
            return

        payload_res = dict(res)
        payload_res["request_id"] = self.request_id
        self.result_ready.emit(payload_res)

        if payload_res.get("ok"):
            self.result.emit(str(payload_res.get("text") or ""))
        else:
            err_msg = str(
                payload_res.get("error_ru")
                or payload_res.get("error")
                or "Не удалось получить ответ ИИ."
            )
            self.result.emit("Ошибка запроса: " + err_msg)


def _widget_can_run_llm(widget) -> bool:
    """Проверить, готов ли виджет запустить ИИ-запрос."""
    if not getattr(widget, "llm_enabled", False):
        return False
    if not getattr(widget, "_last_payload", None):
        return False
    if hasattr(widget, "_has_llm_backend"):
        return bool(widget._has_llm_backend())
    return bool(getattr(widget, "llm_client", None) or getattr(widget, "llm_api_key", ""))


def _safe_thread_running(req) -> bool:
    """Безопасно проверить QThread.isRunning() без RuntimeError на удалённом C++-объекте."""
    if req is None:
        return False
    try:
        return bool(req.isRunning())
    except RuntimeError:
        return False


def _safe_delete_later(obj) -> None:
    """Безопасно вызвать deleteLater() у Qt-объекта."""
    if obj is None:
        return
    try:
        obj.deleteLater()
    except RuntimeError:
        pass


def start_interpretation(widget, force_refresh: bool = False):
    """Запустить асинхронный запрос к ИИ-эксперту для виджета интерпретации."""
    if not _widget_can_run_llm(widget):
        return

    auto_timer = getattr(widget, "_auto_ai_timer", None)
    if auto_timer is not None and auto_timer.isActive():
        auto_timer.stop()

    snapshot = dict(widget._last_payload)

    # Если уже идёт запрос по тем же данным и не запрошено принудительное обновление - не дублируем
    current_req = getattr(widget, "_request", None)
    if _safe_thread_running(current_req):
        if not force_refresh and getattr(current_req, "payload", None) == snapshot and not current_req.is_cancelled():
            return
        if hasattr(widget, "_cancel_active_request"):
            widget._cancel_active_request()
        else:
            current_req.stop()
    elif current_req is not None:
        widget._request = None
        _safe_delete_later(current_req)

    req_seq = int(getattr(widget, "_request_seq", 0)) + 1
    widget._request_seq = req_seq

    eff_api_key = (getattr(widget, "llm_api_key", "") or "").strip()
    request = InterpretationRequest(
        snapshot,
        kind=getattr(widget, "_ai_kind", "colony"),
        api_key=eff_api_key,
        base_url=getattr(widget, "llm_base_url", "") or DEFAULT_AI_BASE_URL,
        primary_model=getattr(widget, "llm_model", "") or DEFAULT_AI_PRIMARY_MODEL,
        fallback_model=getattr(widget, "llm_fallback_model", "") or DEFAULT_AI_FALLBACK_MODEL,
        custom_client=None if eff_api_key else getattr(widget, "llm_client", None),
        force_refresh=force_refresh,
        request_id=req_seq,
        parent=widget,
    )
    widget._request = request

    if hasattr(widget, "_on_ai_request_started"):
        widget._on_ai_request_started()
    else:
        if hasattr(widget, "_gpt_button"):
            widget._gpt_button.setEnabled(False)

    def _on_ready(res_dict: dict):
        if request.is_cancelled():
            return
        if int(res_dict.get("request_id", -1)) != int(getattr(widget, "_request_seq", 0)):
            return
        if widget._last_payload != snapshot:
            return
        if hasattr(widget, "_on_ai_result_ready"):
            widget._on_ai_result_ready(res_dict)
        else:
            text = str(res_dict.get("text") or "")
            widget._last_llm_text = text
            widget._llm_html = widget._render_llm_block(text)
            widget._apply_html(preserve_scroll=True)

    def _on_finished():
        retired = getattr(widget, "_retired_requests", None)
        if isinstance(retired, list) and request in retired:
            retired.remove(request)
        if getattr(widget, "_request", None) is request:
            if hasattr(widget, "_sync_ai_controls"):
                widget._sync_ai_controls()
            elif hasattr(widget, "_gpt_button"):
                widget._gpt_button.setEnabled(_widget_can_run_llm(widget))
        else:
            # Удаляем только уже заменённые/отменённые потоки, чтобы widget._request оставался валидным
            _safe_delete_later(request)

    request.result_ready.connect(_on_ready)
    request.finished.connect(_on_finished)
    request.start()


class _AutoAIMixin:
    """Общая логика авто-ИИ, рендера карточек, статусов и копирования для обоих виджетов."""

    def _init_ai_state(self, kind: str, button_default_text: str):
        self._ai_kind = kind
        self._ai_button_default_text = button_default_text
        self.llm_client = None
        self.llm_model = None
        self.llm_fallback_model = DEFAULT_AI_FALLBACK_MODEL
        self.llm_base_url = DEFAULT_AI_BASE_URL
        self.llm_api_key = ""
        self.llm_key_source = ""
        self.llm_enabled = False
        self.auto_ai_enabled = False

        self._last_payload: Optional[dict] = None
        self._base_html: str = ""
        self._llm_html: str = ""
        self._last_llm_text: str = ""
        self._last_llm_result: Optional[dict] = None
        self._request: Optional[InterpretationRequest] = None
        self._retired_requests: List[InterpretationRequest] = []
        self._request_seq: int = 0
        self._ai_status_state: str = "off"

        self._auto_ai_timer = QTimer(self)
        self._auto_ai_timer.setSingleShot(True)
        self._auto_ai_timer.setInterval(450)
        self._auto_ai_timer.timeout.connect(self._maybe_auto_request_llm)

        self._copy_reset_timer = QTimer(self)
        self._copy_reset_timer.setSingleShot(True)
        self._copy_reset_timer.setInterval(1800)
        self._copy_reset_timer.timeout.connect(self._reset_copy_button_label)

    def _build_ai_toolbar_controls(self):
        """Создать статус-бейдж ИИ, кнопку запуска/обновления ИИ и кнопку копирования."""
        self.lbl_ai_status = QLabel("⚪ ИИ выключен")
        self.lbl_ai_status.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        self._set_ai_status("off")

        self._gpt_button = QPushButton(self._ai_button_default_text)
        self._gpt_button.setToolTip(
            "Запустить или обновить подробную расшифровку от ИИ-эксперта"
        )
        self._gpt_button.setEnabled(False)
        self._gpt_button.setVisible(False)
        self._gpt_button.clicked.connect(
            lambda _checked=False: self.request_llm(force_refresh=True)
        )

        self.btn_copy = QPushButton("📋 Копировать")
        self.btn_copy.setToolTip(
            "Скопировать весь разбор в буфер обмена (для чата MAX/Telegram или журнала пасеки)"
        )
        self.btn_copy.clicked.connect(lambda _checked=False: self._copy_to_clipboard())

    def _has_llm_backend(self) -> bool:
        return bool(
            self.llm_client is not None
            or (self.llm_api_key or "").strip()
        )

    def _is_request_running(self) -> bool:
        return _safe_thread_running(getattr(self, "_request", None))

    def _cancel_active_request(self):
        """Безопасно отменить активный ИИ-запрос и защитить QThread от преждевременного удаления."""
        if hasattr(self, "_auto_ai_timer") and self._auto_ai_timer.isActive():
            self._auto_ai_timer.stop()
        self._request_seq += 1
        req = getattr(self, "_request", None)
        if req is not None:
            try:
                req.stop()
            except RuntimeError:
                pass
            if _safe_thread_running(req):
                if req not in self._retired_requests:
                    self._retired_requests.append(req)
            else:
                _safe_delete_later(req)
            self._request = None

    def _set_ai_status(self, state: str, tooltip: str = ""):
        """Обновить цвет и текст статус-бейджа ИИ."""
        self._ai_status_state = state
        styles = {
            "auto": (
                "🟢 ИИ-расшифровка: авто",
                "#ebfbee",
                "#2b8a3e",
                "#8ce99a",
            ),
            "manual": (
                "🟢 ИИ-расшифровка: по кнопке",
                "#ebfbee",
                "#2b8a3e",
                "#8ce99a",
            ),
            "loading": (
                "⏳ ИИ анализирует...",
                "#e7f5ff",
                "#1864ab",
                "#74c0fc",
            ),
            "offline": (
                "📡 Офлайн-режим",
                "#f1f3f5",
                "#495057",
                "#ced4da",
            ),
            "error": (
                "🟠 Ошибка ИИ",
                "#fff9db",
                "#d9480f",
                "#ffd43b",
            ),
            "off": (
                "⚪ ИИ выключен",
                "#f8f9fa",
                "#6c757d",
                "#dee2e6",
            ),
        }
        text, bg, fg, border = styles.get(state, styles["off"])
        if hasattr(self, "lbl_ai_status"):
            self.lbl_ai_status.setText(text)
            self.lbl_ai_status.setStyleSheet(
                f"QLabel {{ background-color: {bg}; color: {fg}; "
                f"border: 1px solid {border}; border-radius: 10px; "
                f"padding: 2px 9px; font-size: 11px; font-weight: bold; }}"
            )
            if tooltip:
                self.lbl_ai_status.setToolTip(tooltip)
            elif state == "auto":
                self.lbl_ai_status.setToolTip(
                    "При наличии интернета ИИ-эксперт автоматически дополняет разбор"
                )
            elif state == "offline":
                self.lbl_ai_status.setToolTip(
                    "Нет связи с сервером ИИ - показан подробный встроенный разбор"
                )
            elif state == "off":
                self.lbl_ai_status.setToolTip("ИИ-расшифровка отключена в настройках")
            else:
                self.lbl_ai_status.setToolTip("")

    def _sync_ai_controls(self):
        """Синхронизировать видимость, доступность кнопок и статус-бейдж."""
        has_llm = bool(self.llm_enabled and self._has_llm_backend())
        running = self._is_request_running()

        if hasattr(self, "_gpt_button"):
            self._gpt_button.setVisible(has_llm)
            self._gpt_button.setEnabled(has_llm and bool(self._last_payload) and not running)
            if running:
                self._gpt_button.setText("⏳ ИИ анализирует...")
            elif self._ai_status_state in ("error", "offline"):
                self._gpt_button.setText("🔄 Повторить ИИ")
            else:
                self._gpt_button.setText(self._ai_button_default_text)

        if running:
            self._set_ai_status("loading")
        elif not has_llm:
            self._set_ai_status("off")
        elif self._ai_status_state in ("offline", "error"):
            self._set_ai_status(self._ai_status_state)
        else:
            self._set_ai_status("auto" if self.auto_ai_enabled else "manual")

    def _apply_html(self, preserve_scroll: bool = False):
        """Пересобрать итоговый HTML из раздельных _base_html и _llm_html."""
        vbar = self.text_edit.verticalScrollBar() if hasattr(self, "text_edit") else None
        saved_pos = vbar.value() if (preserve_scroll and vbar is not None) else 0
        combined = (self._base_html or "") + (self._llm_html or "")
        self.text_edit.setHtml(combined)
        if preserve_scroll and vbar is not None:
            vbar.setValue(min(saved_pos, vbar.maximum()))

    def _schedule_auto_ai(self):
        """Запланировать автоматическую ИИ-расшифровку через дебаунс 450 мс."""
        if not (self.llm_enabled and self.auto_ai_enabled and self._has_llm_backend()):
            return
        if not self._last_payload:
            return
        if _is_auto_ai_blocked():
            return
        self._auto_ai_timer.start(450)

    def _maybe_auto_request_llm(self):
        """Запустить авто-ИИ после дебаунса, если данные ещё актуальны и авто-режим разрешён."""
        if not (self.llm_enabled and self.auto_ai_enabled and self._has_llm_backend()):
            return
        if not self._last_payload:
            return
        if _is_auto_ai_blocked():
            return
        start_interpretation(self, force_refresh=False)

    def _on_ai_request_started(self):
        """Отобразить плашку загрузки ИИ без потери встроенного разбора сверху."""
        self._llm_html = self._render_llm_loading()
        self._apply_html(preserve_scroll=True)
        self._set_ai_status("loading")
        if hasattr(self, "_gpt_button"):
            self._gpt_button.setEnabled(False)
            self._gpt_button.setText("⏳ ИИ анализирует...")

    def _on_ai_result_ready(self, res: Dict[str, Any]):
        """Применить результат ИИ-эксперта (успех, офлайн или мягкая ошибка)."""
        self._last_llm_result = dict(res)
        if res.get("ok"):
            self._last_llm_text = str(res.get("text") or "")
            self._set_ai_status("auto" if self.auto_ai_enabled else "manual")
        elif res.get("offline") or res.get("is_offline"):
            self._last_llm_text = ""
            self._set_ai_status("offline")
        else:
            self._last_llm_text = ""
            err_tip = str(res.get("error_ru") or res.get("error") or "")
            self._set_ai_status("error", tooltip=err_tip)

        self._llm_html = self._render_llm_result(res)
        self._apply_html(preserve_scroll=True)
        self._sync_ai_controls()

    def _render_llm_loading(self) -> str:
        """Аккуратная синяя плашка ожидания ответа ИИ."""
        if self._ai_kind == "apiary":
            msg = "⏳ ИИ-эксперт анализирует промеры крыльев по всей пасеке и готовит простую расшифровку..."
        else:
            msg = "⏳ ИИ-эксперт анализирует промеры крыльев и готовит простую расшифровку..."
        return (
            '<table width="100%" cellspacing="0" cellpadding="0" '
            'style="margin-top:12px; background-color:#e7f5ff; border:1px solid #74c0fc;">'
            '<tr><td style="padding:10px 12px; color:#1864ab;">'
            f'<b>{html.escape(msg)}</b>'
            '<p style="margin:4px 0 0 0; font-size:12px; color:#3b6ea5;">'
            'Подробный встроенный разбор сверху уже готов и доступен для чтения.'
            '</p></td></tr></table>'
        )

    def _render_llm_result(self, res: Dict[str, Any]) -> str:
        """Отрисовать ответ ИИ, офлайн-плашку или понятную ошибку."""
        if res.get("ok"):
            raw_text = str(res.get("text") or "").strip()
            badge = _format_ai_model_badge(
                res,
                primary_model=self.llm_model or "",
                fallback_model=self.llm_fallback_model or "",
            )
            body_html = render_ai_markdown_to_html(raw_text) if raw_text else "<p>ИИ вернул пустой ответ.</p>"
            return (
                '<table width="100%" cellspacing="0" cellpadding="0" '
                'style="margin-top:12px; background-color:#eefcf7; border:1px solid #63e6be;">'
                '<tr><td style="padding:12px 14px; color:#1f2933;">'
                '<p style="margin:0 0 8px 0;">'
                '<span style="font-size:15px; font-weight:bold; color:#087f5b;">'
                '🤖 Расшифровка ИИ-эксперта</span> '
                '<span style="font-size:11px; color:#0b7285; background-color:#d3f9d8; '
                f'border:1px solid #8ce99a; padding:2px 6px;">{html.escape(badge)}</span>'
                '</p>'
                f'<div style="font-size:13px; color:#212529;">{body_html}</div>'
                '</td></tr></table>'
            )

        if res.get("offline") or res.get("is_offline"):
            return (
                '<table width="100%" cellspacing="0" cellpadding="0" '
                'style="margin-top:12px; background-color:#f1f3f5; border:1px solid #ced4da;">'
                '<tr><td style="padding:10px 12px; color:#495057;">'
                '<p style="margin:0; font-size:13px;">'
                '📡 Нет подключения к интернету - показан подробный встроенный разбор. '
                'При подключении к сети ИИ-эксперт автоматически дополнит заключение.'
                '</p></td></tr></table>'
            )

        err_ru = str(
            res.get("error_ru")
            or res.get("error")
            or "Не удалось получить ответ от ИИ-эксперта."
        ).strip()
        return (
            '<table width="100%" cellspacing="0" cellpadding="0" '
            'style="margin-top:12px; background-color:#fff9db; border:1px solid #ffd43b;">'
            '<tr><td style="padding:10px 12px; color:#5c3c00;">'
            '<p style="margin:0 0 4px 0; font-weight:bold;">🟠 ИИ-эксперт временно не ответил</p>'
            f'<p style="margin:0 0 4px 0; font-size:13px;">{html.escape(err_ru)}</p>'
            '<p style="margin:0; font-size:12px; color:#7c5200;">'
            'Подробный встроенный разбор сверху полностью актуален. '
            'Попробуйте нажать кнопку «🔄 Повторить ИИ» через несколько секунд.'
            '</p></td></tr></table>'
        )

    def _render_llm_block(self, content: str = "") -> str:
        """Обратная совместимость: отрисовать текстовый блок ИИ."""
        if content:
            return self._render_llm_result({"ok": True, "text": str(content)})
        return ""

    def _copy_to_clipboard(self):
        """Скопировать весь текстовый разбор в буфер обмена."""
        plain = (self.text_edit.toPlainText() or "").strip() if hasattr(self, "text_edit") else ""
        if not plain:
            return
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(plain)
        if hasattr(self, "btn_copy"):
            self.btn_copy.setText("✅ Скопировано")
            self._copy_reset_timer.start(1800)

    def _reset_copy_button_label(self):
        if hasattr(self, "btn_copy"):
            self.btn_copy.setText("📋 Копировать")

    def set_llm(
        self,
        client,
        model: Optional[str],
        enabled: bool = True,
        *,
        fallback_model: str = "",
        auto_enabled: bool = False,
        base_url: str = "",
        api_key: str = "",
        key_source: str = "",
    ):
        """Настроить параметры ИИ-расшифровки (совместимо с 3 позиционными аргументами)."""
        self.llm_client = client
        self.llm_model = (model or "").strip() or (DEFAULT_AI_PRIMARY_MODEL if enabled else "")
        self.llm_fallback_model = (fallback_model or "").strip() or DEFAULT_AI_FALLBACK_MODEL
        self.llm_base_url = (base_url or "").strip() or DEFAULT_AI_BASE_URL
        self.llm_api_key = (api_key or "").strip()
        self.llm_key_source = (key_source or "").strip()
        self.llm_enabled = bool(enabled)
        self.auto_ai_enabled = bool(enabled and auto_enabled)

        if not (self.llm_enabled and self._has_llm_backend()):
            self._cancel_active_request()
            self._ai_status_state = "off"
        elif self._ai_status_state == "off":
            self._ai_status_state = "auto" if self.auto_ai_enabled else "manual"

        self._sync_ai_controls()

        # Если данные уже открыты и авто-ИИ только что включился - запустим разбор через дебаунс
        if (
            self.llm_enabled
            and self.auto_ai_enabled
            and self._last_payload
            and not self._last_llm_text
            and not self._is_request_running()
        ):
            self._schedule_auto_ai()

    def request_llm(self, force_refresh: bool = False):
        """Явно запустить ИИ-расшифровку (работает всегда, включая offscreen-тесты)."""
        start_interpretation(self, force_refresh=bool(force_refresh))

    def _cleanup_ai_on_close(self):
        """Остановить таймеры и пометить активный ИИ-запрос отменённым при закрытии виджета."""
        self._cancel_active_request()
        if hasattr(self, "_copy_reset_timer") and self._copy_reset_timer.isActive():
            self._copy_reset_timer.stop()


class InterpretationWidget(QWidget, _AutoAIMixin):
    """Виджет экспертной интерпретации данных (поддерживает все породы справочника)."""

    target_breed_changed = pyqtSignal(str)
    breed_score_mode_changed = pyqtSignal(str)
    mating_mode_changed = pyqtSignal(str)

    def __init__(self, parent=None, title: str = "🐝 Интерпретация данных и вердикт по семье"):
        super().__init__(parent)
        install_russian_dialog_buttons()
        self.title_text = title
        self._rendered_sample_name = None
        self._interpretation_revision = 0
        self._current_data = None
        self._current_wings = None
        self._last_result = None
        self.aggregate_meta = None
        self.target_breed = "auto"
        self.mating_mode = "purebred"
        self.breed_score_mode = BREED_SCORE_MODE_EXCEL
        self._init_ai_state(kind="colony", button_default_text="🔄 Расшифровать с ИИ")
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        header = QVBoxLayout()
        header.setSpacing(6)

        # Строка 1: заголовок + копировать + PDF-паспорт
        header_row1 = QHBoxLayout()
        header_row1.setSpacing(6)
        title = QLabel(self.title_text)
        title.setStyleSheet("font-size: 16px; font-weight: bold; color: #2c5aa0;")
        header_row1.addWidget(title)
        header_row1.addStretch()

        self._build_ai_toolbar_controls()

        header_row1.addWidget(self.btn_copy)

        self.btn_pdf = QPushButton("📄 PDF-Паспорт")
        self.btn_pdf.setToolTip("Сохранить одностраничный сертификат (паспорт) пчелосемьи в PDF")
        self.btn_pdf.clicked.connect(lambda _checked=False: self._export_pdf())
        header_row1.addWidget(self.btn_pdf)
        header.addLayout(header_row1)

        # Строка 2: выбор целевой породы и режима спаривания
        header_row2 = QHBoxLayout()
        header_row2.setSpacing(6)

        lbl_target = QLabel("Целевая порода:")
        lbl_target.setStyleSheet("font-weight: bold; color: #222222;")
        header_row2.addWidget(lbl_target)

        self.breed_combo = QComboBox()
        self.breed_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.breed_combo.setMinimumContentsLength(14)
        self.breed_combo.setMaximumWidth(280)
        self.breed_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.breed_combo.addItem("Авто (по преобладающей породе)", "auto")
        for b_key, b_name_ru in BREED_NAMES_RU.items():
            self.breed_combo.addItem(b_name_ru, b_key)
        self.breed_combo.currentIndexChanged.connect(self._on_breed_combo_changed)
        header_row2.addWidget(self.breed_combo)

        lbl_mode = QLabel("Режим:")
        lbl_mode.setStyleSheet("font-weight: bold; color: #222222; margin-left: 8px;")
        header_row2.addWidget(lbl_mode)

        self.mating_combo = QComboBox()
        self.mating_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.mating_combo.setMinimumContentsLength(14)
        self.mating_combo.setMaximumWidth(260)
        self.mating_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.mating_combo.addItem("🐝 Чистопородная (строгий)", "purebred")
        self.mating_combo.addItem("🔀 Свободноспаренная (мягкий)", "free_mated")
        self.mating_combo.setToolTip(
            "Чистопородная - строгие границы для племенных маток.\n"
            "Свободноспаренная - допускаются большие отклонения (±15% к границам пород)."
        )
        self.mating_combo.currentIndexChanged.connect(self._on_mating_mode_changed)
        header_row2.addWidget(self.mating_combo)
        header_row2.addStretch()
        header.addLayout(header_row2)

        # Строка 3: статус-бейдж ИИ, шкала п.6 и кнопка «Расшифровать с ИИ»
        header_row3 = QHBoxLayout()
        header_row3.setSpacing(8)
        header_row3.addWidget(self.lbl_ai_status)

        lbl_score_scale = QLabel("Шкала п.6:")
        lbl_score_scale.setStyleSheet("font-weight: bold; color: #334e68; margin-left: 8px;")
        header_row3.addWidget(lbl_score_scale)

        self.score_mode_combo = QComboBox()
        self.score_mode_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.score_mode_combo.setMinimumContentsLength(18)
        self.score_mode_combo.setMaximumWidth(270)
        self.score_mode_combo.addItem("По Excel (5 б. за 100%)", BREED_SCORE_MODE_EXCEL)
        self.score_mode_combo.addItem("Испр. порог (5 б. от 90%)", BREED_SCORE_MODE_THRESHOLD_90)
        self.score_mode_combo.setToolTip(
            "Переключатель правила начисления баллов в п.6 (синхронизирован со всеми вкладками):\n"
            "- По Excel: 5 б. только за 100.0%, 90.0-99.9% = 4 б.\n"
            "- Испр. порог: 90.0-100.0% = 5 б., 80.0-89.9% = 4 б., шаг -1 за каждые 10%."
        )
        self.score_mode_combo.currentIndexChanged.connect(self._on_score_mode_changed)
        header_row3.addWidget(self.score_mode_combo)

        header_row3.addStretch()
        header_row3.addWidget(self._gpt_button)
        header.addLayout(header_row3)

        layout.addLayout(header)

        self.text_edit = QTextEdit()
        self.text_edit.setReadOnly(True)
        self.text_edit.setStyleSheet(
            """
            QTextEdit {
                background-color: #ffffff;
                color: #222222;
                border: 1px solid #cccccc;
                border-radius: 5px;
                padding: 10px;
                font-size: 13px;
            }
            """
        )
        layout.addWidget(self.text_edit)

    def _emit_and_refresh(self, signal, value: str):
        # Главное окно может пересчитать эту вкладку прямо при обработке сигнала.
        revision = self._interpretation_revision
        signal.emit(value)
        if self._interpretation_revision == revision and self._current_data is not None:
            self.update_interpretation(self._current_data, aggregate_meta=self.aggregate_meta)

    def _on_breed_combo_changed(self, _index: int):
        self.target_breed = self.breed_combo.currentData() or "auto"
        self._emit_and_refresh(self.target_breed_changed, self.target_breed)

    def _on_mating_mode_changed(self, _index: int):
        """Переключение режима Чистопородная / Свободноспаренная."""
        self.mating_mode = self.mating_combo.currentData() or "purebred"
        self._emit_and_refresh(self.mating_mode_changed, self.mating_mode)

    def _on_score_mode_changed(self, _index: int):
        """Переключение шкалы баллов п.6 (Excel 100% vs 5 б. от 90%)."""
        mode = normalize_breed_score_mode(self.score_mode_combo.currentData())
        if mode == self.breed_score_mode:
            return
        self.breed_score_mode = mode
        self._emit_and_refresh(self.breed_score_mode_changed, mode)

    def set_breed_score_mode(self, mode: str):
        norm = normalize_breed_score_mode(mode)
        self.breed_score_mode = norm
        if hasattr(self, "score_mode_combo"):
            idx = self.score_mode_combo.findData(norm)
            if idx >= 0 and idx != self.score_mode_combo.currentIndex():
                self.score_mode_combo.blockSignals(True)
                self.score_mode_combo.setCurrentIndex(idx)
                self.score_mode_combo.blockSignals(False)

    def get_mating_mode(self) -> str:
        """Вернуть текущий режим: 'purebred' или 'free_mated'."""
        return getattr(self, "mating_mode", "purebred")

    def set_target_breed(self, breed_key: str):
        idx = self.breed_combo.findData(breed_key or "auto")
        if idx >= 0 and idx != self.breed_combo.currentIndex():
            self.breed_combo.blockSignals(True)
            self.breed_combo.setCurrentIndex(idx)
            self.breed_combo.blockSignals(False)
        self.target_breed = breed_key or "auto"

    def refresh_breed_combo(self):
        """Перечитать список пород в выпадающем меню после редактирования эталонов."""
        if not hasattr(self, "breed_combo"):
            return
        prev = self.breed_combo.currentData() or self.target_breed or "auto"
        self.breed_combo.blockSignals(True)
        try:
            self.breed_combo.clear()
            self.breed_combo.addItem("Авто (по преобладающей породе)", "auto")
            for b_key, b_name_ru in BREED_NAMES_RU.items():
                self.breed_combo.addItem(b_name_ru, b_key)
            idx = self.breed_combo.findData(prev)
            if idx >= 0:
                self.breed_combo.setCurrentIndex(idx)
                self.target_breed = prev
            else:
                self.breed_combo.setCurrentIndex(0)
                self.target_breed = "auto"
        finally:
            self.breed_combo.blockSignals(False)

    def set_merged_sample_name(self, name: str):
        """Обновить название объединённой семьи в метаданных (для бейджа и PDF-Паспорта)."""
        cleaned = (name or "").strip()
        if isinstance(self.aggregate_meta, dict):
            self.aggregate_meta["sample_name"] = cleaned
            if (
                self._last_result is not None
                and isinstance(self._current_data, list)
                and self._rendered_sample_name != cleaned
            ):
                self._render_result(self._last_result, preserve_llm=True)

    def set_message(self, msg: str):
        self._cancel_active_request()
        self._last_payload = None
        self._base_html = ""
        self._llm_html = ""
        self._last_llm_text = ""
        self._last_llm_result = None
        self.text_edit.setText(msg)
        self._sync_ai_controls()

    def _evaluate_index_for_breed(self, val: float, breed_key: str, index_name: str, unit: str = ""):
        """Оценить среднее значение индекса относительно стандарта выбранной породы.

        В режиме 'free_mated' (свободноспаренная) границы расширяются на 15%,
        т.к. свободноспаренные матки дают более широкий разброс признаков.
        """
        if not breed_key or breed_key not in BREEDS:
            return "Вне эталонных стандартов чистых пород", "bad"

        lo, hi = BREEDS[breed_key][index_name]
        breed_ru = format_breed_ru(breed_key, short=True)
        span = max(1e-6, hi - lo)

        # Свободноспаренная: расширить границы на 15%
        mating = getattr(self, "mating_mode", "purebred")
        if mating == "free_mated":
            expansion = 0.15 * span
            lo -= expansion
            hi += expansion
            span = max(1e-6, hi - lo)

        margin_inner = 0.08 * span
        margin_outer = 0.18 * span

        range_str = f"{lo:.2f}…{hi:.2f}{unit}" if index_name != "HI" else f"{lo:.3f}…{hi:.3f}"
        mode_hint = " (свободн.)" if mating == "free_mated" else ""

        if (lo + margin_inner) <= val <= (hi - margin_inner):
            return f"В уверенном стандарте породы {breed_ru}{mode_hint} (норма {range_str})", "good"
        if lo <= val <= hi:
            return f"Укладывается в границы породы {breed_ru}{mode_hint} (норма {range_str}, ближе к краю диапазона)", "good"
        if (lo - margin_outer) <= val <= (hi + margin_outer):
            return f"Небольшое отклонение от стандарта {breed_ru}{mode_hint} (норма {range_str}) - возможна лёгкая примесь", "warn"
        return f"Выходит за пределы стандарта породы {breed_ru}{mode_hint} (норма {range_str})", "bad"

    def update_data(self, image_data, target_breed: str = None, aggregate_meta: Optional[dict] = None):
        """Алиас для update_interpretation."""
        return self.update_interpretation(
            image_data, target_breed=target_breed, aggregate_meta=aggregate_meta
        )

    def update_interpretation(
        self,
        image_data,
        target_breed: str = None,
        aggregate_meta: Optional[dict] = None,
        breed_score_mode: Optional[str] = None,
    ):
        """Обновить интерпретацию для изображения или списка крыльев."""
        self._interpretation_revision += 1
        if target_breed is not None:
            self.set_target_breed(target_breed)
        if breed_score_mode is not None:
            self.set_breed_score_mode(breed_score_mode)
        self._current_data = image_data
        self.aggregate_meta = aggregate_meta if isinstance(image_data, list) else None

        if not image_data or (isinstance(image_data, ImageData) and not image_data.wings):
            self._current_wings = None
            self._last_result = None
            self.set_message("Нет данных для интерпретации")
            return

        kwargs = {
            "target_breed": self.target_breed,
            "mating_mode": self.mating_mode,
            "breed_score_mode": self.breed_score_mode,
            "comb_age": self._get_comb_age(),
        }
        if isinstance(image_data, list):
            self._current_wings = image_data
            modes = self.aggregate_meta or {}
            analyze = ColonyAnalysisService.analyze_wings
        else:
            self._current_wings = image_data.wings
            modes = vars(image_data)
            analyze = ColonyAnalysisService.analyze_image
        params = inspect.signature(analyze).parameters
        kwargs.update({k: modes[k] for k in ("caste", "science_mode", "hamuli_counts", "extra_venation_flags")
                       if k in modes and k in params})
        res = analyze(image_data, **kwargs)
        if modes.get("caste") == "drone":
            res.caste = "drone"
        self._last_result = res

        if not res.ci.values and getattr(res, "caste", "worker") != "drone":
            self.set_message("Недостаточно данных для анализа")
            return

        self._render_result(res, preserve_llm=False)

    def _get_comb_age(self) -> str:
        if isinstance(self.aggregate_meta, dict):
            return str(self.aggregate_meta.get("comb_age") or "").strip()
        return str(getattr(self._current_data, "comb_age", "") or "").strip()

    def update_hindwing(self, image, drone_result):
        if image is self._current_data and getattr(self._last_result, "caste", None) == "drone":
            self._last_result.drone_result = drone_result
            self._render_result(self._last_result)

    def _get_current_sample_name(self) -> str:
        if isinstance(self._current_data, ImageData):
            return self._current_data.path.stem
        if isinstance(self.aggregate_meta, dict):
            return (self.aggregate_meta.get("sample_name") or "").strip()
        return ""

    def _render_result(self, res, preserve_llm: bool = False):
        """Отрисовать встроенную карточку простым языком и запустить авто-ИИ при необходимости."""
        if not preserve_llm:
            self._cancel_active_request()
            self._llm_html = ""
            self._last_llm_text = ""
            self._last_llm_result = None
            if self._ai_status_state in ("offline", "error", "loading"):
                self._ai_status_state = "auto" if self.auto_ai_enabled else "manual"

        if getattr(res, "caste", "worker") == "drone":
            self._render_drone_result(res)
        else:
            self._render_worker_result(res)
        self._apply_html(preserve_scroll=preserve_llm)
        self._sync_ai_controls()

        if not preserve_llm:
            self._schedule_auto_ai()

    def _render_drone_result(self, res):
        drone = getattr(res, "drone_result", None)
        if drone is None:
            modes = self.aggregate_meta or getattr(self._current_data, "__dict__", {})
            drone = analyze_drone_colony(
                [w for w in self._current_wings or [] if not w.template_points_pending],
                target_breed=res.eval_breed, hamuli_counts=modes.get("hamuli_counts"),
                auto_reference=self.target_breed != res.eval_breed,
                extra_venation_flags=modes.get("extra_venation_flags"), image_dpi=modes.get("dpi"),
            )
            res.drone_result = drone
        ci = "нет промеров"
        if drone.valid_count:
            ci = f"{drone.ci.mean:.3f}"
            standard = DRONE_BREED_STANDARDS.get(drone.target_breed)
            if standard:
                ci += f" (порог {standard['min_mean_ci']:.2f} для выбранного ориентира)"
        hamuli = getattr(drone.hindwing, "mean_hamuli", None)
        hooks = "нет промеров" if hamuli is None else f"в среднем {hamuli:.1f}"
        self._base_html = (
            '<table width="100%" bgcolor="#e7f5ff" cellpadding="8"><tr><td>'
            '<h3>Режим: Трутни (отцовская семья)</h3>'
            f'<p>{html.escape(drone.reference_label)}.</p>'
            f'<p><b>{html.escape(drone.verdict_title)}</b> {html.escape(" ".join(drone.recommendations))}</p>'
            f'<p>Средний кубитальный индекс (CI): {ci}.<br>'
            f'Крыльев ниже 11 класса (CI &lt; 1.40): {drone.below_class_11_count} из {drone.valid_count}.<br>'
            f'Зацепки на заднем крыле: {hooks}.</p></td></tr></table>'
        )
        self._rendered_sample_name = self._get_current_sample_name()
        self._last_payload = {"kind": "colony", "sample_name": self._rendered_sample_name, "caste": "drone",
                              "drone_result": drone.to_summary_dict()}

    def _render_worker_result(self, res):
        eval_breed_ru = format_breed_ru(res.eval_breed) if res.eval_breed else (
            f"Вне эталонов (ближайший профиль: {format_breed_ru(res.closest_breed, short=True)})"
            if res.closest_breed else "Вне эталонов"
        )

        ci_txt, ci_state = self._evaluate_index_for_breed(res.ci.mean, res.eval_breed, "CI")
        dsa_txt, dsa_state = self._evaluate_index_for_breed(res.dsa.mean, res.eval_breed, "DsA", "°")
        hi_txt, hi_state = self._evaluate_index_for_breed(res.hi.mean, res.eval_breed, "HI")

        def icon(state):
            return {"good": "✅", "warn": "🟡", "bad": "❌"}.get(state, "🔵")

        card_colors = {
            "elite": ("#ebfbee", "#2b8a3e", "🏆"),
            "good": ("#ebfbee", "#2b8a3e", "✅"),
            "warn": ("#fff9db", "#e67700", "🟡"),
            "bad": ("#fff5f5", "#c92a2a", "❌"),
            "neutral": ("#f8f9fa", "#495057", "🔵"),
        }
        bg_hex, border_hex, badge_icon = card_colors.get(
            res.verdict_level, ("#f8f9fa", "#2c5aa0", "🐝")
        )

        in_cnt = len(res.wings_in_eval_breed)

        out_wings = res.wings_out_of_eval_breed
        if out_wings:
            out_str = ", ".join(f"№{n}" for n in out_wings[:15])
            if len(out_wings) > 15:
                out_str += f" … (всего {len(out_wings)})"
        else:
            out_str = "нет (все крылья попали в стандарт)"

        rutt = res.ruttner
        rutt_html = (
            f"в минус (как у Среднерусской, <b>-</b>): <b>{rutt.get('minus', 0)}</b> ({rutt.get('pct_minus', 0.0):.0f}%) / "
            f"около 0° (-0.5..+0.5°): <b>{rutt.get('zero', 0)}</b> ({rutt.get('pct_zero', 0.0):.0f}%) / "
            f"в плюс (как у Карники/Карпатки, <b>+</b>): <b>{rutt.get('plus', 0)}</b> ({rutt.get('pct_plus', 0.0):.0f}%)"
        )

        other_breeds_list = []
        for b_key, cnt in sorted(res.breed_counts.items(), key=lambda kv: -kv[1]):
            if cnt > 0:
                other_breeds_list.append(
                    f"{html.escape(format_breed_ru(b_key, short=True))}: <b>{cnt}</b> кр."
                )
        breeds_breakdown_html = (
            ", ".join(other_breeds_list)
            if other_breeds_list
            else "крылья не попали в чистые эталоны"
        )

        agg_badge_html = ""
        self._rendered_sample_name = None
        if isinstance(self.aggregate_meta, dict):
            source_paths = _extract_source_paths(self.aggregate_meta)
            n_files = len(source_paths) or int(self.aggregate_meta.get("files_count", 0) or 0)
            files_preview = _format_source_files_preview(source_paths, limit=5) if source_paths else ""
            sample_name_meta = (self.aggregate_meta.get("sample_name") or "").strip()
            self._rendered_sample_name = sample_name_meta
            detail_parts = []
            if sample_name_meta:
                detail_parts.append(f"<b>{html.escape(sample_name_meta)}</b>")
            if files_preview:
                detail_parts.append(html.escape(files_preview))
            details_suffix = f": {' - '.join(detail_parts)}" if detail_parts else ""
            agg_badge_html = (
                f'<p style="margin:0 0 8px 0; padding:5px 8px; background-color:#e7f5ff; '
                f'border:1px solid #74c0fc; border-radius:4px; color:#1864ab; font-size:12px;">'
                f'🔗 Объединено {_plural_scans(n_files)} ({res.assessment_count} крыльев){details_suffix}</p>'
            )

        # Подробная встроенная офлайн-расшифровка простым языком (готовый HTML от ai_interpreter)
        offline_raw = ""
        tergite_color = ""
        if isinstance(self._current_data, ImageData):
            tergite_color = str(getattr(self._current_data, "tergite_color", "") or "").strip()
        elif isinstance(self.aggregate_meta, dict):
            tergite_color = str(self.aggregate_meta.get("tergite_color") or "").strip()

        try:
            offline_raw = build_offline_human_explanation(
                res,
                wings=self._current_wings,
                mating_mode=self.mating_mode,
                tergite_color=tergite_color,
            )
        except Exception:
            offline_raw = ""

        offline_block_html = ""
        if offline_raw and str(offline_raw).strip():
            stripped_offline = str(offline_raw).strip()
            if stripped_offline.startswith("<"):
                offline_block_html = stripped_offline
            else:
                offline_inner_html = render_ai_markdown_to_html(stripped_offline)
                offline_block_html = (
                    '<table width="100%" cellspacing="0" cellpadding="0" '
                    'style="background-color:#f8fbff; border:1px solid #cfe2f3; margin-bottom:10px;">'
                    '<tr><td style="padding:10px 12px;">'
                    '<p style="margin:0 0 6px 0; font-weight:bold; color:#1b4965; font-size:14px;">'
                    '💬 Простыми словами о семье (встроенный разбор)</p>'
                    f'<div style="font-size:13px; color:#212529;">{offline_inner_html}</div>'
                    '</td></tr></table>'
                )

        disabled_note = (
            f" (исключено галочкой: {res.disabled_wings_count})"
            if res.disabled_wings_count
            else ""
        )

        tergite_row_html = (
            f"  <li><b>Окрас брюшка (желтизна тергитов):</b> {html.escape(tergite_color)}</li>\n"
            if tergite_color
            else ""
        )
        prob_parts = getattr(res, "breed_prob_parts", None) or {}
        parts_txt = (
            f" <i>(CI {prob_parts.get('ci', 0.0) * 100.0:.0f}% × DsA {prob_parts.get('dsa', 0.0) * 100.0:.0f}% × HI {prob_parts.get('hi', 0.0) * 100.0:.0f}%)</i>"
            if prob_parts
            else ""
        )

        match = sample_match(res)
        match_html = "<li>Для сравнения выберите эталон и проверьте наличие полных промеров.</li>"
        if match:
            match_html = (
                f"<li><b>В эталоне по трём промерам</b> {match.matched} из {match.n} ({match.pct:.1f}%).</li>"
                f"<li><b>Интервал Уилсона 95%</b> {match.low:.1f}-{match.high:.1f}%. {SAMPLING_NOTE}</li>"
                f"<li><b>Перекрытие диапазонов</b> {match.overlap:.1f}%{parts_txt} "
                f"({res.breed_score:+d} балл.{' - режим «5 б. от 90%»' if getattr(res, 'breed_score_mode', 'excel_strict') == 'threshold_90' else ''}). "
                f"{OVERLAP_NOTE}</li>"
            )
            scope = "с допуском режима" if self.mating_mode == "free_mated" else "по эталону"
            if self.mating_mode == "free_mated":
                match_html += f"<li>С допуском режима подходят {in_cnt} из {match.n}.</li>"
            match_html += f"<li>Крылья с отклонениями {scope} - {out_str}</li>"

        self._base_html = f"""
<table width="100%" cellspacing="0" cellpadding="0" style="background-color:{bg_hex}; border:2px solid {border_hex}; margin-bottom:10px;">
  <tr><td style="padding:10px 12px;">
    {agg_badge_html}
    <h3 style="margin:0 0 6px 0; color:{border_hex};">{badge_icon} {html.escape(res.verdict_title)} - {res.total_score} из {res.max_possible_score} баллов</h3>
    <p style="margin:4px 0; font-size:14px;"><b>Определённая / оцениваемая порода:</b> {html.escape(eval_breed_ru)}</p>
    <p style="margin:4px 0;"><b>Что делать пасечнику:</b> {html.escape(res.verdict_recommendation)}</p>
  </td></tr>
</table>
{offline_block_html}
<h4>📋 Насколько семья попадает в стандарт породы:</h4>
<ul>
  <li><b>Проверено крыльев в расчёте:</b> {res.assessment_count}{disabled_note}</li>
  {match_html}
  <li><b>Совпадения по эталонам</b> {breeds_breakdown_html}. Крыло может подходить нескольким эталонам.</li>
{tergite_row_html}</ul>

<h4>🔬 Разбор трёх главных промеров крыла:</h4>
<ul>
  <li><b>Кубитальный индекс (CI, соотношение двух отрезков жилки):</b> <b>{res.ci.mean:.3f} ± {res.ci.sem:.3f}</b> ({res.alpatov_pct:.1f}% по Алпатову, разброс {res.ci.cv:.1f}%) - {icon(ci_state)} {ci_txt} <i>(ровность семьи: +{res.ci_score}, балл за отклонения: +{res.ci_hyb_score})</i></li>
  <li><b>Дискоидальное смещение (DsA, угол сдвига жилки):</b> <b>{res.dsa.mean:+.2f}° ± {res.dsa.sem:.2f}°</b> - {icon(dsa_state)} {dsa_txt} <i>(балл за отклонения: +{res.dsa_hyb_score})</i><br>
      <span style="color:#444444;">Сдвиг жилки: {rutt_html}</span></li>
  <li><b>Гантельный индекс (HI, форма ячейки крыла):</b> <b>{res.hi.mean:.3f} ± {res.hi.sem:.3f}</b> (разброс {res.hi.cv:.1f}%) - {icon(hi_state)} {hi_txt} <i>(ровность семьи: +{res.hi_score}, балл за отклонения: +{res.hi_hyb_score})</i></li>
</ul>
"""

        sample_name = self._get_current_sample_name()
        self._last_payload = build_colony_ai_payload(
            res,
            self._current_wings or [],
            sample_name=sample_name,
            mating_mode=self.mating_mode,
            aggregate_meta=self.aggregate_meta,
            tergite_color=tergite_color,
            comb_age=res.comb_age,
        )

    def _export_pdf(self):
        wings = (
            self._current_data
            if isinstance(self._current_data, list)
            else getattr(self._current_data, "wings", None)
        )
        if not self._current_data or not wings or not self._last_result or not self._last_result.assessment_count:
            QMessageBox.warning(
                self, "PDF-Паспорт", "Нет пригодных крыльев. Проверьте разметку и галочки."
            )
            return

        subtitle = None
        if isinstance(self._current_data, ImageData):
            default_path = str(
                self._current_data.path.with_name(
                    f"{self._current_data.path.stem}_паспорт.pdf"
                )
            )
            sample_name = self._current_data.path.stem
        elif isinstance(self.aggregate_meta, dict):
            sample_name = (
                (self.aggregate_meta.get("sample_name") or "").strip()
                or "Сводная проба"
            )
            safe_name = _sanitize_filename(sample_name, fallback="Паспорт_пчелосемьи")
            source_paths = _extract_source_paths(self.aggregate_meta)
            raw_dir = self.aggregate_meta.get("default_dir")
            default_dir = (
                Path(raw_dir)
                if raw_dir
                else (source_paths[0].parent if source_paths else Path.cwd())
            )
            default_path = str(default_dir / f"{safe_name}_паспорт.pdf")
            if source_paths:
                names_preview = _format_source_files_preview(source_paths, limit=5)
                subtitle = f"Объединено {_plural_files(len(source_paths))}: {names_preview}"
        else:
            default_path = "Паспорт_пчелосемьи.pdf"
            sample_name = "Сводная проба"

        get_folder = getattr(self.window(), "_get_dialog_dir", None)
        if get_folder is not None:
            default_path = str(get_folder() / Path(default_path).name)
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить PDF-Паспорт пчелосемьи",
            default_path,
            "PDF Документ (*.pdf)",
            options=QFileDialog.DontUseNativeDialog,
        )
        if not path:
            return
        try:
            queen_num = ""
            tergite_val = ""
            apiary = ""
            notes = ""
            if isinstance(self._current_data, ImageData):
                queen_num = str(getattr(self._current_data, "queen_number", "") or "").strip()
                tergite_val = str(getattr(self._current_data, "tergite_color", "") or "").strip()
                apiary = self._current_data.apiary
                notes = self._current_data.notes
            elif isinstance(self.aggregate_meta, dict):
                queen_num = str(self.aggregate_meta.get("queen_number") or "").strip()
                tergite_val = str(self.aggregate_meta.get("tergite_color") or "").strip()
                apiary = str(self.aggregate_meta.get("apiary") or "")
                notes = str(self.aggregate_meta.get("notes") or "")
            modes = self.aggregate_meta or getattr(self._current_data, "__dict__", {})
            data, analysis_res = prepare_passport_sample(
                self._current_data, self.aggregate_meta, self._last_result,
                caste=modes.get("caste", "worker"), science_mode=modes.get("science_mode", False),
                mating_mode=self.mating_mode, target_breed=self.target_breed,
                breed_score_mode=self.breed_score_mode, comb_age=self._get_comb_age(),
            )
            _call_generate_pdf_passport(
                data,
                path,
                sample_name=sample_name,
                target_breed=self.target_breed,
                analysis_result=analysis_res,
                subtitle=subtitle,
                queen_number=queen_num,
                tergite_color=tergite_val,
                p4_style=getattr(self, "p4_style", "balanced"),
                apiary=apiary,
                notes=notes,
                comb_age=self._get_comb_age(),
            )
            set_folder = getattr(self.window(), "_remember_dialog_dir", None)
            if set_folder is not None:
                set_folder(Path(path).parent)
            QMessageBox.information(
                self, "PDF-Паспорт готов", f"PDF-Паспорт успешно сохранён:\n{path}"
            )
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка создания PDF", str(exc))

    def closeEvent(self, event):
        self._cleanup_ai_on_close()
        super().closeEvent(event)


class GlobalInterpretationWidget(QWidget, _AutoAIMixin):
    """Агрегированная интерпретация по всем открытым пробам пасеки (адаптивная ко всем породам)."""

    def __init__(self, parent=None, title: str = "🌐 Общая интерпретация по пасеке"):
        super().__init__(parent)
        self.title_text = title
        self.breed_score_mode = BREED_SCORE_MODE_EXCEL
        self.mating_mode = "purebred"
        self.target_breed = "auto"
        self._single_family = False
        self._init_ai_state(kind="apiary", button_default_text="🔄 Разбор пасеки с ИИ")
        self._setup_ui()

    def set_breed_score_mode(self, mode: str):
        self.breed_score_mode = normalize_breed_score_mode(mode)

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        header = QVBoxLayout()
        header.setSpacing(6)

        header_row1 = QHBoxLayout()
        header_row1.setSpacing(6)
        title = QLabel(self.title_text)
        title.setStyleSheet("font-size: 16px; font-weight: bold; color: #2c5aa0;")
        header_row1.addWidget(title)
        header_row1.addStretch()

        self._build_ai_toolbar_controls()
        self.btn_ai_refresh = self._gpt_button
        header_row1.addWidget(self.btn_copy)
        header.addLayout(header_row1)

        header_row2 = QHBoxLayout()
        header_row2.setSpacing(8)
        self.lbl_ai_status.setWordWrap(True)
        header_row2.addWidget(self.lbl_ai_status)
        header_row2.addStretch()
        header_row2.addWidget(self._gpt_button)
        header.addLayout(header_row2)

        layout.addLayout(header)

        self.text_edit = QTextEdit()
        self.text_edit.setReadOnly(True)
        self.text_edit.setStyleSheet(
            """
            QTextEdit {
                background-color: #ffffff;
                color: #222222;
                border: 1px solid #cccccc;
                border-radius: 5px;
                padding: 10px;
                font-size: 13px;
            }
            """
        )
        layout.addWidget(self.text_edit)

    def _sync_ai_controls(self):
        _AutoAIMixin._sync_ai_controls(self)
        if self._single_family:
            self.btn_ai_refresh.setEnabled(False)
            self.btn_ai_refresh.setToolTip("Доступно при открытии 2 и более семей")
            self._set_ai_status("off")
            self.lbl_ai_status.setText(
                "ИИ пасеки: открыта 1 семья (используйте вкладку «🐝 Интерпретация»)"
            )
            self.lbl_ai_status.setToolTip("Доступно при открытии 2 и более семей")
        else:
            self.btn_ai_refresh.setToolTip(
                "Запустить или обновить подробную расшифровку от ИИ-эксперта"
            )

    def set_message(self, msg: str):
        self._single_family = False
        self._cancel_active_request()
        self._last_payload = None
        self._base_html = ""
        self._llm_html = ""
        self._last_llm_text = ""
        self._last_llm_result = None
        self.text_edit.setText(msg)
        self._sync_ai_controls()

    def _detect_shape(self, values, min_gap: float = 0.25):
        finite = np.asarray(values, dtype=float)
        ordered = np.sort(finite[np.isfinite(finite)])
        if len(ordered) < 6:
            return []
        min_group = max(3, (len(ordered) + 4) // 5)
        candidates = np.diff(ordered)[min_group - 1:len(ordered) - min_group]
        if len(candidates):
            split = int(np.argmax(candidates)) + min_group
            gap = float(ordered[split] - ordered[split - 1])
            within = max(ordered[split - 1] - ordered[0], ordered[-1] - ordered[split])
            if gap >= max(min_gap, within):
                return ["на графике две разнесённые группы крыльев, проверьте разметку и данные семьи"]
        if np.std(ordered) < 0.03 * abs(np.mean(ordered)):
            return ["очень узкий разброс промеров"]
        return []

    def update_global(
        self,
        images: dict,
        single_mode: bool = False,
        breed_score_mode: Optional[str] = None,
        mating_mode: Optional[str] = None,
        target_breed: Optional[str] = None,
    ):
        if breed_score_mode is not None:
            self.set_breed_score_mode(breed_score_mode)
        if mating_mode is not None:
            self.mating_mode = mating_mode
        if target_breed is not None:
            self.target_breed = target_breed
        if single_mode:
            self.set_message(
                "Включён режим «🔗 Объединить в 1 семью»: сейчас все выбранные файлы анализируются вместе как одна семья.\n\n"
                "Сводный результат смотрите во вкладках «📊 Анализ результатов» и «🐝 Интерпретация».\n"
                "Чтобы сравнить несколько семей между собой, снимите галочку «🔗 Объединить в 1 семью» в верхней панели."
            )
            return
        if not images:
            self.set_message("Нет данных для интерпретации.")
            return

        summaries = []
        for path_str, img in images.items():
            if not img or not img.wings:
                continue
            res = analyze_colony(
                img,
                target_breed=self.target_breed,
                reanalyze_wings=True,
                mating_mode=self.mating_mode,
                breed_score_mode=self.breed_score_mode,
            )
            if not res.total:
                continue
            name = Path(path_str).name
            drone = getattr(res, "drone_result", None) if getattr(res, "caste", "worker") == "drone" else None
            if drone is not None:
                summaries.append({
                    "name": name,
                    "breed_ru": drone.reference_label,
                    "score": None,
                    "verdict": drone.verdict_title,
                    "wings": res.assessment_count,
                    "ci": drone.ci.mean,
                    "issues": [],
                })
                continue
            issues = []
            if res.assessment_count >= MIN_FAMILY_WINGS:
                if bool((res.bimodality or {}).get("is_bimodal")):
                    issues.append(
                        f"CI: {(res.bimodality or {}).get('summary_ru') or 'два пика распределения CI'}"
                    )
                issues += [f"DsA: {p}" for p in self._detect_shape(res.dsa.values, min_gap=2.0)]
                issues += [f"HI: {p}" for p in self._detect_shape(res.hi.values, min_gap=0.06)]
            summaries.append(
                {
                    "name": name,
                    "breed": res.eval_breed,
                    "breed_ru": res.eval_breed_ru if res.eval_breed else "Эталон не определён",
                    "sample_match": sample_match(res),
                    "score": res.total_score,
                    "max_score": getattr(res, "max_possible_score", 18),
                    "verdict": res.verdict_title,
                    "verdict_level": getattr(res, "verdict_level", "neutral"),
                    "wings": res.assessment_count,
                    "ci": res.ci.mean,
                    "ci_cv": res.ci.cv,
                    "dsa": res.dsa.mean,
                    "hi": res.hi.mean,
                    "hi_cv": res.hi.cv,
                    "id_pct": res.id_wings_pct,
                    "match_pct": res.breed_match_pct,
                    "issues": issues,
                }
            )

        if not summaries:
            self.set_message("Нет данных для интерпретации.")
            return

        self._single_family = len(summaries) == 1
        self._cancel_active_request()
        self._llm_html = ""
        self._last_llm_text = ""
        self._last_llm_result = None
        if self._ai_status_state in ("offline", "error", "loading"):
            self._ai_status_state = "auto" if self.auto_ai_enabled else "manual"

        # Трутни остаются в порядке открытия после оценённых семей рабочих пчёл.
        summaries.sort(
            key=lambda s: () if s["score"] is None else (s["score"], s["match_pct"], s["id_pct"]),
            reverse=True,
        )
        evaluated = [s for s in summaries if s["wings"] >= MIN_FAMILY_WINGS]
        incomplete = [s for s in summaries if s["wings"] < MIN_FAMILY_WINGS]
        workers = [s for s in evaluated if s["score"] is not None and s["wings"] >= MIN_ADVICE_WINGS]
        preliminary = [s for s in evaluated if s["wings"] < MIN_ADVICE_WINGS]
        best = [s for s in workers if s["score"] >= 12 and s["verdict_level"] != "bad"][:3]
        weak = [s for s in workers if s["score"] < 10]
        incomplete_hint = (
            "Соберите 24-30 крыльев (минимум 24 по Н. И. Кривцову)"
        )
        for sample in incomplete:
            if not sample["wings"]:
                sample["verdict"] = "Нет пригодных крыльев. Проверьте разметку."
            elif not self._single_family:
                sample["verdict"] = (
                    f"Мало крыльев для оценки семьи ({sample['wings']} шт.). {incomplete_hint}."
                )
        for sample in preliminary:
            sample["verdict"] += f". {incomplete_hint}."

        total_wings = sum(int(s.get("wings", 0)) for s in summaries)
        elite_cnt = sum(1 for s in workers if s["score"] >= 15)
        mid_cnt = sum(1 for s in workers if 10 <= s["score"] < 15)
        admix_cnt = len(weak)

        def fmt_item(s):
            if not s["wings"]:
                return f"<b>{html.escape(s['name'])}</b> - {html.escape(s['verdict'])}"
            if s["score"] is None:
                return (
                    f"<b>{html.escape(s['name'])}</b> - трутни. {html.escape(s['breed_ru'])}. "
                    f"<b>{html.escape(s['verdict'])}</b>. Крыльев: {s['wings']}, CI {s['ci']:.3f}."
                )
            probs = "; ".join(s["issues"]) if s["issues"] else (
                "для оценки маловато данных" if s["wings"] < MIN_ADVICE_WINGS else "без расслоения"
            )
            reference = html.escape(s["breed_ru"])
            if s["breed"]:
                reference = f"эталон «<b>{reference}</b>»"
                match = s["sample_match"]
                if match is not None:
                    reference += f", в его границах по трём промерам {match.matched} из {match.n} ({match.pct:.1f}%)"
            return (
                f"<b>{html.escape(s['name'])}</b> - {reference}, "
                f"оценка: <b>{s['score']}/{s.get('max_score', 18)}</b> ({html.escape(s['verdict'])}), "
                f"крыльев: {s.get('wings', 0)}, CI {s['ci']:.3f}, DsA {s['dsa']:+.2f}°, HI {s['hi']:.3f}, "
                f"график: {html.escape(probs)}"
            )

        if self._single_family:
            self._last_payload = None
            self._base_html = (
                '<table width="100%" cellspacing="0" cellpadding="0" '
                'style="background-color:#e7f5ff; border:1px solid #74c0fc;">'
                '<tr><td style="padding:10px 12px; color:#1864ab;">'
                '<b>Сейчас открыта 1 семья - вкладка «Общая интерпретация» '
                'сравнивает несколько семей (от 2 и более).</b> '
                'Подробный разбор этой семьи смотрите во вкладке «🐝 Интерпретация»; '
                'общий ИИ пасеки отключён.</td></tr></table>'
                f'<p>{fmt_item(summaries[0])}</p>'
            )
            if incomplete:
                self._base_html += f"<p>{incomplete_hint}.</p>"
            self._apply_html(preserve_scroll=False)
            self._sync_ai_controls()
            return

        mode_caption = (
            " | <b>Шкала п.6:</b> 5 б. от 90%"
            if self.breed_score_mode == BREED_SCORE_MODE_THRESHOLD_90
            else ""
        )
        lines = [
            '<table width="100%" cellspacing="0" cellpadding="0" style="background-color:#f8f9fa; border:1px solid #ced4da; margin-bottom:10px;">',
            '<tr><td style="padding:10px 12px;">',
            f'<h3 style="margin:0 0 6px 0; color:#1c3d6e;">🌐 Сводка по пасеке: {_plural_colonies(len(summaries))} ({_plural_wings(total_wings)})</h3>',
            (
                f'<p style="margin:0; font-size:13px;">'
                f'Племенные и чистые (15-18 баллов): <b>{elite_cnt}</b> | '
                f'Хорошие для отбора (10-14 баллов): <b>{mid_cnt}</b> | '
                f'С примесью (меньше 10 баллов): <b>{admix_cnt}</b> | '
                f'Неполные пробы: <b>{len(incomplete) + len(preliminary)}</b>{mode_caption}</p>'
            ),
            "</td></tr></table>",
        ]

        lines.append("<p><b>🏆 Лучшие семьи для вывода маток (от 24 крыльев):</b></p>")
        if best:
            lines.append("<ul>")
            for s in best:
                lines.append(f"<li>{fmt_item(s)}</li>")
            lines.append("</ul>")
        elif workers:
            lines.append("<p>Среди оценённых семей подходящих для вывода маток пока нет.</p>")
        else:
            lines.append("<p>Пока нет достаточных проб рабочих пчёл.</p>")

        promising = [s for s in preliminary if s["score"] is not None and s["score"] >= 12]
        if promising:
            lines.append("<p><b>Высокие баллы в малых пробах. Сначала доберите крылья.</b></p><ul>")
            lines.extend(f"<li>{fmt_item(s)}</li>" for s in promising[:3])
            lines.append("</ul>")

        if weak:
            lines.append(
                "<p><b>🟠 Семья с самой сильной примесью (кандидат на замену матки):</b></p>"
            )
            lines.append(f"<p>{fmt_item(weak[-1])}</p>")
        elif any(s["score"] is not None and s["score"] < 10 for s in preliminary):
            lines.append("<p>По малой пробе нельзя определить, какая семья - кандидат на замену матки.</p>")

        if evaluated:
            lines.append("<p><b>📋 Полный рейтинг семей на пасеке:</b></p><ol>")
            for s in evaluated:
                lines.append(f"<li>{fmt_item(s)}</li>")
            lines.append("</ol>")

        if incomplete:
            lines.append("<p><b>Неполные пробы (мало крыльев):</b></p><ul>")
            for s in incomplete:
                lines.append(f"<li><b>{html.escape(s['name'])}</b> - {html.escape(s['verdict'])}</li>")
            lines.append("</ul>")

        lines.append(
            "<p><b>📊 Проверка ровности семей (нет ли смешения разных пород внутри одного улья):</b></p><ul>"
        )
        any_issues = False
        for s in evaluated:
            if s["issues"]:
                any_issues = True
                lines.append(
                    f"<li><b>{html.escape(s['name'])}</b> ({html.escape(s['breed_ru'])}): "
                    f"{html.escape('; '.join(s['issues']))}</li>"
                )
        if not any(s["score"] is not None for s in evaluated):
            lines.append("<li>Для оценки формы распределения пока мало крыльев рабочих пчёл.</li>")
        elif not any_issues:
            lines.append(
                "<li>В оценённых пробах нет заметного разрыва между группами крыльев.</li>"
            )
        lines.append("</ul>")

        shape_issues = [
            f"{s['name']} ({s['breed_ru']}): {', '.join(s['issues'])}"
            for s in summaries
            if s["issues"]
        ]
        self._base_html = "\n".join(lines)
        self._last_payload = build_apiary_ai_payload([s for s in summaries if s["score"] is not None], shape_issues)
        drones = [s for s in summaries if s["score"] is None]
        if drones:
            self._last_payload["drone_families"] = [
                {field: s[field] for field in ("name", "breed_ru", "wings", "ci", "verdict")} for s in drones
            ]
            self._last_payload.update(colonies_count=len(summaries), total_wings=total_wings)

        self._apply_html(preserve_scroll=False)
        self._sync_ai_controls()
        self._schedule_auto_ai()

    def closeEvent(self, event):
        self._cleanup_ai_on_close()
        super().closeEvent(event)
