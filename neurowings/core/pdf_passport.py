#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NeuroWings - Генератор одностраничного PDF-Паспорта (Сертификата морфометрии пчелосемьи).
"""

from __future__ import annotations

import os
import tempfile
import textwrap
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Union
import numpy as np

from .constants import (
    APP_NAME, APP_VERSION, APP_TELEGRAM_LABEL,
    BREEDS, BREED_COLORS_HEX, BREED_SHORT_NAMES_RU
)
from .data_models import Wing, ImageData
from .colony_analysis import ColonyAnalysisResult, analyze_colony


def _draw_confidence_ellipse(ax, x_vals, y_vals, color="#d9480f", label="Область 95% семьи"):
    """Нарисовать 95% доверительный эллипс двумерного распределения (x_vals, y_vals)."""
    from matplotlib.patches import Ellipse

    x = np.asarray(x_vals, dtype=float)
    y = np.asarray(y_vals, dtype=float)
    if x.size < 3 or y.size < 3:
        return
    cov = np.cov(x, y)
    if not np.all(np.isfinite(cov)):
        return
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    if vals[0] <= 1e-9 or vals[1] <= 1e-9:
        return

    theta = float(np.degrees(np.arctan2(*vecs[:, 0][::-1])))
    # chi2(df=2, p=0.95) = 5.991 -> sqrt(5.991) = 2.4477
    width, height = 2.0 * 2.4477 * np.sqrt(vals)
    ellipse = Ellipse(
        xy=(float(np.mean(x)), float(np.mean(y))),
        width=float(width),
        height=float(height),
        angle=theta,
        edgecolor=color,
        facecolor=color,
        alpha=0.14,
        linewidth=2.0,
        linestyle="--",
        label=label,
        zorder=4,
    )
    ax.add_patch(ellipse)


def _compute_axis_limits(
    values: List[float],
    base_lo: float,
    base_hi: float,
    pad_frac: float = 0.10,
    min_pad: float = 0.0,
    extra_hi_pad: float = 0.0,
) -> tuple[float, float]:
    """Вычислить пределы оси с запасом >= pad_frac, чтобы не обрезать крайние точки и подписи."""
    lo, hi = float(base_lo), float(base_hi)
    if values:
        v_min = float(min(values))
        v_max = float(max(values))
        span = max(v_max - v_min, (base_hi - base_lo) * 0.35)
        pad = max(span * pad_frac, min_pad)
        lo = min(lo, v_min - pad)
        hi = max(hi, v_max + pad + extra_hi_pad)
    return lo, hi


def generate_pdf_passport(
    data: Union[ImageData, List[Wing]],
    output_path: Union[str, Path],
    sample_name: Optional[str] = None,
    target_breed: Optional[str] = None,
    analysis_result: Optional[ColonyAnalysisResult] = None,
    subtitle: Optional[str] = None,
    queen_number: Optional[str] = None,
) -> Path:
    """
    Сгенерировать одностраничный PDF-Паспорт морфометрии пчелосемьи (формат A4).

    Параметры:
        data: ImageData или список крыльев Wing.
        output_path: Путь к создаваемому PDF-файлу.
        sample_name: Название пробы / семьи для заголовка.
        target_breed: Целевая порода для оценки (или None / "auto").
        analysis_result: Предрассчитанный ColonyAnalysisResult (опционально).
        subtitle: Дополнительная подпись под заголовком (например, список объединённых сканов).
        queen_number: Необязательный номер матки для печати в шапке паспорта.

    Возвращает путь к созданному PDF-файлу.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.gridspec import GridSpec

    # Поддержка обоих порядков аргументов: (data, output_path) и (output_path, data)
    if isinstance(data, (str, Path)) and not isinstance(output_path, (str, Path)):
        data, output_path = output_path, data

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(data, ImageData):
        wings = data.wings
        default_title = data.path.stem
        if not queen_number:
            queen_number = getattr(data, "queen_number", "")
    else:
        wings = list(data or [])
        default_title = "Сводная проба"

    queen_clean = " ".join(str(queen_number or "").split()).strip()
    if len(queen_clean) > 36:
        queen_clean = queen_clean[:33].rstrip(" ,;:-") + "..."

    title_str = sample_name or default_title
    res = analysis_result or analyze_colony(
        data,
        target_breed=target_breed,
        reanalyze_wings=not isinstance(data, list),
    )

    plt.style.use("default")
    # Лист A4 вертикальный (8.27 x 11.69 дюймов)
    fig = plt.figure(figsize=(8.27, 11.69), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    gs = GridSpec(
        4, 3,
        figure=fig,
        height_ratios=[1.38, 1.48, 2.25, 1.32],
        hspace=0.46,
        wspace=0.28,
        left=0.07,
        right=0.96,
        top=0.96,
        bottom=0.08,
    )

    # 1. ШАПКА ПАСПОРТА
    ax_header = fig.add_subplot(gs[0, :])
    ax_header.axis("off")

    level_colors = {
        "elite": ("#ebfbee", "#2b8a3e"),
        "good": ("#ebfbee", "#2b8a3e"),
        "warn": ("#fff9db", "#e67700"),
        "bad": ("#fff5f5", "#c92a2a"),
        "neutral": ("#f8f9fa", "#495057"),
    }
    bg_hex, border_hex = level_colors.get(res.verdict_level, ("#f8f9fa", "#2c5aa0"))

    header_box = Rectangle(
        (0.0, 0.02), 1.0, 0.96,
        transform=ax_header.transAxes,
        facecolor=bg_hex,
        edgecolor=border_hex,
        linewidth=1.8,
        zorder=1,
    )
    ax_header.add_patch(header_box)

    date_str = datetime.now().strftime("%d.%m.%Y %H:%M")
    subtitle_clean = " ".join(str(subtitle).split()) if subtitle else ""
    if len(subtitle_clean) > 95:
        subtitle_clean = subtitle_clean[:92].rstrip(" ,;:-") + "..."

    title_display = f"ПАСПОРТ МОРФОМЕТРИИ ПЧЕЛОСЕМЬИ: «{title_str}»"
    if len(title_display) > 53:
        title_display = title_display[:49].rstrip(" ,;:-.") + "...»"

    ax_header.text(
        0.03, 0.91,
        title_display,
        fontsize=10.2, fontweight="bold", color="#1a1a1a", va="top",
        transform=ax_header.transAxes, zorder=2,
    )
    ax_header.text(
        0.97, 0.90,
        f"Дата: {date_str}",
        fontsize=8.5, color="#444444", ha="right", va="top",
        transform=ax_header.transAxes, zorder=2,
    )

    if subtitle_clean:
        ax_header.text(
            0.03, 0.76,
            subtitle_clean,
            fontsize=7.9, color="#495057", va="top",
            transform=ax_header.transAxes, zorder=2,
        )
        breed_y = 0.61
        stats_y = 0.46
        verdict_y = 0.30
    else:
        breed_y = 0.73
        stats_y = 0.55
        verdict_y = 0.37

    in_target_count = len(res.wings_in_eval_breed)
    in_target_pct = (100.0 * in_target_count / res.total) if res.total > 0 else 0.0

    breed_line = (
        f"Порода: {res.eval_breed_ru}  |  "
        f"Балл: {res.total_score} из {res.max_possible_score}"
    )
    breed_fontsize = 9.4 if len(breed_line) <= 68 else 8.6
    if queen_clean:
        breed_fontsize = min(breed_fontsize, 8.9 if len(breed_line) <= 58 else 8.2)
    ax_header.text(
        0.03, breed_y,
        breed_line,
        fontsize=breed_fontsize, fontweight="bold", color=border_hex, va="top",
        transform=ax_header.transAxes, zorder=2,
    )
    if queen_clean:
        ax_header.text(
            0.97, breed_y,
            f"Матка №: {queen_clean}",
            fontsize=8.8, fontweight="bold", color="#1864ab", ha="right", va="top",
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor="#e7f5ff",
                edgecolor="#74c0fc",
                linewidth=0.8,
            ),
            transform=ax_header.transAxes, zorder=3,
        )

    stats_line = (
        f"Крыльев: {res.total}  |  "
        f"В стандартах пород: {res.identified} ({res.id_wings_pct:.1f}%)  |  "
        f"В выбранной породе: {in_target_count} ({in_target_pct:.1f}%)"
    )
    stats_fontsize = 8.4 if len(stats_line) <= 90 else 7.8
    ax_header.text(
        0.03, stats_y,
        stats_line,
        fontsize=stats_fontsize, fontweight="bold", color="#343a40", va="top",
        transform=ax_header.transAxes, zorder=2,
    )

    conclusion_raw = f"Заключение: {res.verdict_title}. {res.verdict_recommendation}"
    conclusion_wrapped = textwrap.fill(conclusion_raw, width=98)
    conclusion_fontsize = 7.7 if conclusion_wrapped.count("\n") >= 2 else 8.3
    ax_header.text(
        0.03, verdict_y,
        conclusion_wrapped,
        fontsize=conclusion_fontsize, color="#222222", va="top",
        transform=ax_header.transAxes, zorder=2,
        linespacing=1.22,
    )

    # 2. СВОДНАЯ ТАБЛИЦА ПОКАЗАТЕЛЕЙ И КЛАССОВ РУТТНЕРА
    ax_table = fig.add_subplot(gs[1, :])
    ax_table.axis("off")
    ax_table.set_title(
        "Основные промеры крыльев семьи",
        fontsize=11, fontweight="bold", color="#2c5aa0", loc="left", pad=5,
    )

    rutt = res.ruttner
    rutt_str = (
        f"-: {rutt.get('minus', 0)} ({rutt.get('pct_minus', 0.0):.0f}%) | "
        f"0: {rutt.get('zero', 0)} ({rutt.get('pct_zero', 0.0):.0f}%)\n"
        f"+: {rutt.get('plus', 0)} ({rutt.get('pct_plus', 0.0):.0f}%)"
    )

    eval_ranges = BREEDS.get(res.eval_breed or "", {})
    ci_std_str = f"{eval_ranges['CI'][0]:.2f} .. {eval_ranges['CI'][1]:.2f}" if "CI" in eval_ranges else "-"
    dsa_std_str = f"{eval_ranges['DsA'][0]:+.2f}° .. {eval_ranges['DsA'][1]:+.2f}°" if "DsA" in eval_ranges else "-"
    hi_std_str = f"{eval_ranges['HI'][0]:.3f} .. {eval_ranges['HI'][1]:.3f}" if "HI" in eval_ranges else "-"

    col_labels = [
        "Показатель",
        "Среднее ±\nточность",
        "СКО\n(σ)",
        "Разброс\n(Kvar)",
        "Мин .. Макс",
        "Стандарт\nпороды",
        "Баллы\n(ровн./чист.)",
    ]
    col_widths = [0.205, 0.140, 0.075, 0.215, 0.135, 0.125, 0.105]

    def _fmt_cv_integrity(cv_val: float, integrity_txt: str) -> str:
        if "(" in integrity_txt:
            wrapped = integrity_txt.replace(" (", "\n(", 1)
            return f"{cv_val:.1f}%\n{wrapped}"
        return f"{cv_val:.1f}%\n({integrity_txt})"

    table_rows = [
        [
            "Кубит. индекс (CI)",
            f"{res.ci.mean:.3f} ± {res.ci.sem:.3f}\n({res.alpatov_pct:.1f}% Алпатова)",
            f"{res.ci.std:.3f}",
            _fmt_cv_integrity(res.ci.cv, res.ci_integrity),
            f"{res.ci.min_val:.2f} .. {res.ci.max_val:.2f}",
            ci_std_str,
            f"+{res.ci_score} / +{res.ci_hyb_score}",
        ],
        [
            "Дискоид. смещение (DsA)",
            f"{res.dsa.mean:+.2f}° ± {res.dsa.sem:.2f}°",
            f"{res.dsa.std:.2f}°",
            f"Классы Руттнера:\n{rutt_str}",
            f"{res.dsa.min_val:+.2f}° .. {res.dsa.max_val:+.2f}°",
            dsa_std_str,
            f"- / +{res.dsa_hyb_score}",
        ],
        [
            "Гантельный индекс (HI)",
            f"{res.hi.mean:.3f} ± {res.hi.sem:.3f}",
            f"{res.hi.std:.3f}",
            _fmt_cv_integrity(res.hi.cv, res.hi_integrity),
            f"{res.hi.min_val:.3f} .. {res.hi.max_val:.3f}",
            hi_std_str,
            f"+{res.hi_score} / +{res.hi_hyb_score}",
        ],
    ]

    tbl_height = 0.93
    tbl = ax_table.table(
        cellText=table_rows,
        colLabels=col_labels,
        colWidths=col_widths,
        loc="center",
        cellLoc="center",
        bbox=[0.0, 0.0, 1.0, tbl_height],
    )
    tbl.auto_set_font_size(False)

    # Распределяем высоты строк пропорционально числу строк текста (у DsA 3 строки с классами Руттнера)
    row_fracs = [0.21, 0.24, 0.31, 0.24]
    row_heights = [f * tbl_height for f in row_fracs]
    row_ys = []
    cur_y = tbl_height
    for rh in row_heights:
        cur_y -= rh
        row_ys.append(max(0.0, cur_y))

    for (row_i, col_i), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cccccc")
        cell.set_linewidth(0.8)
        cell.PAD = 0.03
        cell.set_height(row_heights[row_i])
        cell.set_y(row_ys[row_i])
        if row_i == 0:
            cell.set_facecolor("#e7f5ff")
            cell.set_text_props(fontsize=6.9, weight="bold", color="#1864ab", linespacing=1.15)
        else:
            cell.set_facecolor("#f8f9fa" if row_i % 2 == 0 else "#ffffff")
            cell.set_text_props(fontsize=7.0, color="#222222", linespacing=1.16)

    # 3. ТРИ 2D-КАРТЫ ПОРОДНОСТИ: DsA ↔ CI, HI ↔ CI и DsA ↔ HI
    ax_2d_dsa = fig.add_subplot(gs[2, 0])
    ax_2d_hi = fig.add_subplot(gs[2, 1])
    ax_2d_dsa_hi = fig.add_subplot(gs[2, 2])

    b_dsa_lo = min((r["DsA"][0] for r in BREEDS.values()), default=-15.31)
    b_dsa_hi = max((r["DsA"][1] for r in BREEDS.values()), default=12.39)
    b_ci_lo = min((r["CI"][0] for r in BREEDS.values()), default=0.76)
    b_ci_hi = max((r["CI"][1] for r in BREEDS.values()), default=5.67)
    b_hi_lo = min((r["HI"][0] for r in BREEDS.values()), default=0.616)
    b_hi_hi = max((r["HI"][1] for r in BREEDS.values()), default=1.420)

    dsa_xlim = _compute_axis_limits(
        res.dsa.values, base_lo=min(-16.0, b_dsa_lo - 0.7), base_hi=max(13.5, b_dsa_hi + 1.0),
        pad_frac=0.10, min_pad=1.6, extra_hi_pad=0.5
    )
    ci_ylim = _compute_axis_limits(
        res.ci.values, base_lo=min(0.65, b_ci_lo - 0.1), base_hi=max(5.85, b_ci_hi + 0.15),
        pad_frac=0.10, min_pad=0.30, extra_hi_pad=0.10
    )
    hi_lim = _compute_axis_limits(
        res.hi.values, base_lo=min(0.58, b_hi_lo - 0.04), base_hi=max(1.46, b_hi_hi + 0.04),
        pad_frac=0.10, min_pad=0.05, extra_hi_pad=0.02
    )

    legend_handles = []
    for b_key, b_ranges in BREEDS.items():
        color = BREED_COLORS_HEX.get(b_key, "#888888")
        short_ru = BREED_SHORT_NAMES_RU.get(b_key, b_key)
        dsa_lo, dsa_hi = b_ranges["DsA"]
        ci_lo, ci_hi = b_ranges["CI"]
        hi_lo, hi_hi = b_ranges["HI"]

        rect1 = Rectangle(
            (dsa_lo, ci_lo), dsa_hi - dsa_lo, ci_hi - ci_lo,
            facecolor=color, edgecolor=color, alpha=0.14, linewidth=1.1,
            label=short_ru, zorder=1,
        )
        ax_2d_dsa.add_patch(rect1)
        legend_handles.append(rect1)

        rect2 = Rectangle(
            (hi_lo, ci_lo), hi_hi - hi_lo, ci_hi - ci_lo,
            facecolor=color, edgecolor=color, alpha=0.14, linewidth=1.1,
            zorder=1,
        )
        ax_2d_hi.add_patch(rect2)

        rect3 = Rectangle(
            (dsa_lo, hi_lo), dsa_hi - dsa_lo, hi_hi - hi_lo,
            facecolor=color, edgecolor=color, alpha=0.14, linewidth=1.1,
            zorder=1,
        )
        ax_2d_dsa_hi.add_patch(rect3)

    ax_2d_dsa.set_xlim(*dsa_xlim)
    ax_2d_dsa.set_ylim(*ci_ylim)
    ax_2d_hi.set_xlim(*hi_lim)
    ax_2d_hi.set_ylim(*ci_ylim)
    ax_2d_dsa_hi.set_xlim(*dsa_xlim)
    ax_2d_dsa_hi.set_ylim(*hi_lim)

    if res.ci.values and res.dsa.values and res.hi.values:
        in_set = set(res.wings_in_eval_breed)
        pts_data = [
            (w_num, float(ci_v), float(dsa_v), float(hi_v), w_num in in_set)
            for w_num, ci_v, dsa_v, hi_v in zip(
                res.wing_numbers_valid, res.ci.values, res.dsa.values, res.hi.values
            )
        ]

        for draw_ok in (True, False):
            subset = [p for p in pts_data if p[4] is draw_ok]
            if not subset:
                continue
            pt_color = "#2b8a3e" if draw_ok else "#e03131"
            z_pts = 5.0 if draw_ok else 5.5
            ax_2d_dsa.scatter(
                [p[2] for p in subset],
                [p[1] for p in subset],
                c=pt_color, s=20, edgecolors="white", linewidth=0.45, zorder=z_pts,
            )
            ax_2d_hi.scatter(
                [p[3] for p in subset],
                [p[1] for p in subset],
                c=pt_color, s=20, edgecolors="white", linewidth=0.45, zorder=z_pts,
            )
            ax_2d_dsa_hi.scatter(
                [p[2] for p in subset],
                [p[3] for p in subset],
                c=pt_color, s=20, edgecolors="white", linewidth=0.45, zorder=z_pts,
            )

        _draw_confidence_ellipse(ax_2d_dsa, res.dsa.values, res.ci.values, color="#d9480f")
        center_handle = ax_2d_dsa.scatter(
            [res.dsa.mean], [res.ci.mean],
            c="#d9480f", marker="X", s=58, edgecolors="black", linewidth=0.7,
            label="Центр семьи", zorder=7,
        )
        legend_handles.append(center_handle)

        _draw_confidence_ellipse(ax_2d_hi, res.hi.values, res.ci.values, color="#d9480f")
        ax_2d_hi.scatter(
            [res.hi.mean], [res.ci.mean],
            c="#d9480f", marker="X", s=58, edgecolors="black", linewidth=0.7, zorder=7,
        )

        _draw_confidence_ellipse(ax_2d_dsa_hi, res.dsa.values, res.hi.values, color="#d9480f")
        ax_2d_dsa_hi.scatter(
            [res.dsa.mean], [res.hi.mean],
            c="#d9480f", marker="X", s=58, edgecolors="black", linewidth=0.7, zorder=7,
        )

        # Компактные подписи номеров проблемных крыльев (выбросов) с чередованием смещения против слипания
        outliers = sorted([p for p in pts_data if not p[4]], key=lambda p: (p[2], p[1]))
        offsets = [(4.0, 3.0), (4.0, -7.5), (-4.0, 3.0), (-4.0, -7.5)]
        for idx_o, (w_num, ci_v, dsa_v, hi_v, _ok) in enumerate(outliers[:10]):
            ox, oy = offsets[idx_o % len(offsets)]
            ha_o = "left" if ox >= 0 else "right"
            va_o = "bottom" if oy >= 0 else "top"
            ax_2d_dsa.annotate(
                str(w_num), (dsa_v, ci_v),
                textcoords="offset points", xytext=(ox, oy),
                ha=ha_o, va=va_o,
                fontsize=6.1, color="#7f1d1d", fontweight="semibold", zorder=8,
            )
            ax_2d_dsa_hi.annotate(
                str(w_num), (dsa_v, hi_v),
                textcoords="offset points", xytext=(ox, oy),
                ha=ha_o, va=va_o,
                fontsize=6.1, color="#7f1d1d", fontweight="semibold", zorder=8,
            )

    ax_2d_dsa.axvline(0.0, color="#666666", linestyle=":", linewidth=0.9)
    ax_2d_dsa.set_title("Карта: DsA (°) ↔ CI", fontsize=9.5, fontweight="bold", color="#222222", pad=4)
    ax_2d_dsa.set_xlabel("DsA (°)", fontsize=8.0)
    ax_2d_dsa.set_ylabel("CI", fontsize=8.0)
    ax_2d_dsa.tick_params(labelsize=7.5)
    ax_2d_dsa.grid(True, linestyle="--", alpha=0.3)

    ax_2d_hi.axvline(0.923, color="#666666", linestyle=":", linewidth=0.9)
    ax_2d_hi.set_title("Карта: HI ↔ CI", fontsize=9.5, fontweight="bold", color="#222222", pad=4)
    ax_2d_hi.set_xlabel("HI", fontsize=8.0)
    ax_2d_hi.set_ylabel("CI", fontsize=8.0)
    ax_2d_hi.tick_params(labelsize=7.5)
    ax_2d_hi.grid(True, linestyle="--", alpha=0.3)

    ax_2d_dsa_hi.axvline(0.0, color="#666666", linestyle=":", linewidth=0.9)
    ax_2d_dsa_hi.axhline(0.923, color="#666666", linestyle=":", linewidth=0.9)
    ax_2d_dsa_hi.set_title("Карта: DsA (°) ↔ HI", fontsize=9.5, fontweight="bold", color="#222222", pad=4)
    ax_2d_dsa_hi.set_xlabel("DsA (°)", fontsize=8.0)
    ax_2d_dsa_hi.set_ylabel("HI", fontsize=8.0)
    ax_2d_dsa_hi.tick_params(labelsize=7.5)
    ax_2d_dsa_hi.grid(True, linestyle="--", alpha=0.3)

    if legend_handles:
        ax_2d_hi.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.11),
            ncol=min(7, len(legend_handles)),
            fontsize=6.9,
            frameon=True,
            facecolor="#ffffff",
            edgecolor="#dee2e6",
            handlelength=1.2,
            columnspacing=0.9,
            borderpad=0.3,
        )

    # 4. ТРИ ГИСТОГРАММЫ РАСПРЕДЕЛЕНИЯ (CI, DsA, HI)
    hist_specs = [
        (gs[3, 0], res.ci.values, "Распределение CI", "CI", "#4dabf7", "CI"),
        (gs[3, 1], res.dsa.values, "Распределение DsA (°)", "Градусы", "#69db7c", "DsA"),
        (gs[3, 2], res.hi.values, "Распределение HI", "HI", "#ffa94d", "HI"),
    ]
    for subplot_spec, vals, h_title, xlabel, bar_color, idx_key in hist_specs:
        ax_h = fig.add_subplot(subplot_spec)
        if vals:
            bins_cnt = min(12, max(5, len(vals) // 2))
            ax_h.hist(vals, bins=bins_cnt, color=bar_color, edgecolor="#333333", alpha=0.75)
            mean_v = float(np.mean(vals))
            ax_h.axvline(mean_v, color="#d9480f", linestyle="--", linewidth=1.5, label=f"Ср.={mean_v:.2f}")
            if res.eval_breed and res.eval_breed in BREEDS:
                lo, hi_b = BREEDS[res.eval_breed][idx_key]
                ax_h.axvspan(lo, hi_b, color="#2b8a3e", alpha=0.15, label="Норма")
            ax_h.legend(fontsize=7.0, loc="upper right")
        else:
            ax_h.text(0.5, 0.5, "Нет данных", ha="center", va="center", transform=ax_h.transAxes)
        ax_h.set_title(h_title, fontsize=9.5, fontweight="bold")
        ax_h.set_xlabel(xlabel, fontsize=8.0)
        ax_h.set_ylabel("Крыльев", fontsize=8.0)
        ax_h.tick_params(labelsize=7.5)
        ax_h.grid(True, linestyle="--", alpha=0.3)

    # 5. ПОДВАЛ
    score_mode_note = (
        "  |  Порог п.6: 5 б. от 90%"
        if getattr(res, "breed_score_mode", "excel_strict") == "threshold_90"
        else ""
    )
    fig.text(
        0.5, 0.028,
        "Шкала Карташёва v2.5 (макс. 18): 17-18 Элита (родоначальница)  |  15-16 Репродуктор  |  10-14 Селекция  |  5-9 Пользовательная  |  <5 Не пригодна"
        + score_mode_note,
        ha="center", va="bottom", fontsize=7.1 if score_mode_note else 7.3, color="#555555",
    )
    fig.text(
        0.5, 0.010,
        f"Создано в программе {APP_NAME} (NeuroWings) v{APP_VERSION} • {APP_TELEGRAM_LABEL}",
        ha="center", va="bottom", fontsize=8.2, color="#555555", style="italic",
    )

    fd, temp_pdf = tempfile.mkstemp(dir=target.parent, prefix=target.stem + "_", suffix=".pdf")
    os.close(fd)
    try:
        fig.savefig(temp_pdf, format="pdf", facecolor="#ffffff")
        plt.close(fig)
        os.replace(temp_pdf, target)
    finally:
        plt.close(fig)
        if os.path.exists(temp_pdf):
            os.unlink(temp_pdf)

    return target
