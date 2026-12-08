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
    else:
        wings = list(data or [])
        default_title = "Сводная проба"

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
        height_ratios=[1.38, 1.48, 2.28, 1.36],
        hspace=0.35,
        wspace=0.28,
        left=0.07,
        right=0.95,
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
    breed_fontsize = 9.6 if len(breed_line) <= 72 else 8.8
    ax_header.text(
        0.03, breed_y,
        breed_line,
        fontsize=breed_fontsize, fontweight="bold", color=border_hex, va="top",
        transform=ax_header.transAxes, zorder=2,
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

    # 3. 2D-КАРТА ПОРОДНОСТИ (DsA vs CI и HI vs CI)
    ax_2d_dsa = fig.add_subplot(gs[2, 0:2])
    ax_2d_hi = fig.add_subplot(gs[2, 2])

    dsa_xlim = _compute_axis_limits(
        res.dsa.values, base_lo=-16.0, base_hi=13.5, pad_frac=0.10, min_pad=1.8, extra_hi_pad=0.6
    )
    ci_ylim = _compute_axis_limits(
        res.ci.values, base_lo=0.65, base_hi=5.85, pad_frac=0.10, min_pad=0.35, extra_hi_pad=0.10
    )
    hi_xlim = _compute_axis_limits(
        res.hi.values, base_lo=0.58, base_hi=1.46, pad_frac=0.10, min_pad=0.06, extra_hi_pad=0.02
    )

    # Разводим подписи пород по свободным углам их прямоугольников, чтобы исключить
    # наложение Кавказской и Степной и перекрытие Карники легендой в левом верхнем углу.
    breed_label_anchors = {
        "Mellifera":  ("left",  "top",     0.25, -0.06),
        "Caucasica":  ("left",  "top",     0.12, -0.05),
        "Macedonica": ("right", "bottom", -0.14,  0.05),
        "Ligustica":  ("left",  "top",     0.15, -0.05),
        "Carpatica":  ("right", "bottom", -0.16,  0.05),
        "Carnica":    ("right", "top",    -0.20, -0.08),
    }

    x_span = max(dsa_xlim[1] - dsa_xlim[0], 1e-6)
    y_span = max(ci_ylim[1] - ci_ylim[0], 1e-6)
    # Примерный масштаб смещения в points -> нормализованные координаты оси ax_2d_dsa (~325 x 210 pt)
    pt_to_nx = 1.0 / 325.0
    pt_to_ny = 1.0 / 210.0
    breed_label_boxes: List[tuple[float, float, float, float]] = []

    for b_key, b_ranges in BREEDS.items():
        color = BREED_COLORS_HEX.get(b_key, "#888888")
        short_ru = BREED_SHORT_NAMES_RU.get(b_key, b_key)
        dsa_lo, dsa_hi = b_ranges["DsA"]
        ci_lo, ci_hi = b_ranges["CI"]
        hi_lo, hi_hi = b_ranges["HI"]

        rect1 = Rectangle(
            (dsa_lo, ci_lo), dsa_hi - dsa_lo, ci_hi - ci_lo,
            facecolor=color, edgecolor=color, alpha=0.12, linewidth=1.2,
            label=short_ru, zorder=1,
        )
        ax_2d_dsa.add_patch(rect1)

        ha, va, dx, dy = breed_label_anchors.get(b_key, ("left", "top", 0.25, -0.08))
        lx = (dsa_lo if ha == "left" else dsa_hi) + dx
        ly = (ci_hi if va == "top" else ci_lo) + dy
        ax_2d_dsa.text(
            lx, ly, short_ru,
            fontsize=7.0,
            color=color,
            fontweight="bold",
            alpha=0.92,
            ha=ha,
            va=va,
            bbox=dict(
                boxstyle="round,pad=0.15",
                facecolor="#ffffff",
                edgecolor="none",
                alpha=0.72,
            ),
            zorder=3,
        )

        # Сохраняем ориентировочный прямоугольник подписи породы в нормализованных координатах,
        # чтобы подписи номеров крыльев не наезжали на названия пород.
        bnx = (lx - dsa_xlim[0]) / x_span
        bny = (ly - ci_ylim[0]) / y_span
        bw = (len(short_ru) * 4.5 + 5.0) * pt_to_nx
        bh = 10.0 * pt_to_ny
        bx0 = bnx if ha == "left" else bnx - bw
        by0 = bny - bh if va == "top" else bny
        breed_label_boxes.append((bx0, by0, bx0 + bw, by0 + bh))

        rect2 = Rectangle(
            (hi_lo, ci_lo), hi_hi - hi_lo, ci_hi - ci_lo,
            facecolor=color, edgecolor=color, alpha=0.12, linewidth=1.2,
            zorder=1,
        )
        ax_2d_hi.add_patch(rect2)

    ax_2d_dsa.set_xlim(*dsa_xlim)
    ax_2d_dsa.set_ylim(*ci_ylim)
    ax_2d_hi.set_xlim(*hi_xlim)
    ax_2d_hi.set_ylim(*ci_ylim)

    if res.ci.values and res.dsa.values:
        in_set = set(res.wings_in_eval_breed)
        pts_data = [
            (w_num, float(ci_v), float(dsa_v), float(hi_v), w_num in in_set)
            for w_num, ci_v, dsa_v, hi_v in zip(
                res.wing_numbers_valid, res.ci.values, res.dsa.values, res.hi.values
            )
        ]

        # Сначала рисуем точки в стандарте, затем выбросы поверх, чтобы выбросы не терялись
        for draw_ok in (True, False):
            subset = [p for p in pts_data if p[4] is draw_ok]
            if not subset:
                continue
            pt_color = "#2b8a3e" if draw_ok else "#e03131"
            z_pts = 5.0 if draw_ok else 5.5
            ax_2d_dsa.scatter(
                [p[2] for p in subset],
                [p[1] for p in subset],
                c=pt_color, s=26, edgecolors="white", linewidth=0.6, zorder=z_pts,
            )
            ax_2d_hi.scatter(
                [p[3] for p in subset],
                [p[1] for p in subset],
                c=pt_color, s=22, edgecolors="white", linewidth=0.5, zorder=z_pts,
            )

        _draw_confidence_ellipse(ax_2d_dsa, res.dsa.values, res.ci.values, color="#d9480f")
        ax_2d_dsa.scatter(
            [res.dsa.mean], [res.ci.mean],
            c="#d9480f", marker="X", s=70, edgecolors="black", linewidth=0.8,
            label=f"Центр ({res.dsa.mean:+.1f}°, {res.ci.mean:.2f})", zorder=7,
        )
        _draw_confidence_ellipse(ax_2d_hi, res.hi.values, res.ci.values, color="#d9480f")
        ax_2d_hi.scatter(
            [res.hi.mean], [res.ci.mean],
            c="#d9480f", marker="X", s=60, edgecolors="black", linewidth=0.8, zorder=7,
        )

        # Greedy-фильтр перекрытия для подписей номеров крыльев:
        # 1) выбросы подписываем в первую очередь (от самых дальних к ближним);
        # 2) избегаем наложений с другими подписями крыльев, названиями пород, легендой и маркерами.
        mean_nx = (res.dsa.mean - dsa_xlim[0]) / x_span
        mean_ny = (res.ci.mean - ci_ylim[0]) / y_span
        all_pts_norm = [
            (w_num, (dsa_v - dsa_xlim[0]) / x_span, (ci_v - ci_ylim[0]) / y_span)
            for w_num, ci_v, dsa_v, _hi_v, _ok in pts_data
        ]

        def _boxes_overlap(
            a: tuple[float, float, float, float],
            b: tuple[float, float, float, float],
            pad_x: float = 0.0,
            pad_y: float = 0.0,
        ) -> bool:
            return not (
                a[2] + pad_x <= b[0]
                or b[2] + pad_x <= a[0]
                or a[3] + pad_y <= b[1]
                or b[3] + pad_y <= a[1]
            )

        def _label_priority(item):
            _wn, ci_v, dsa_v, _hi_v, ok = item
            nx = (dsa_v - dsa_xlim[0]) / x_span
            ny = (ci_v - ci_ylim[0]) / y_span
            dist_sq = (nx - mean_nx) ** 2 + (ny - mean_ny) ** 2
            return (0 if not ok else 1, -dist_sq)

        legend_box = (0.0, 0.72, 0.48, 1.0)
        center_box = (mean_nx - 0.018, mean_ny - 0.024, mean_nx + 0.018, mean_ny + 0.024)
        placed_boxes: List[tuple[float, float, float, float]] = [center_box]
        placed_centers: List[tuple[float, float]] = [(mean_nx, mean_ny)]

        for w_num, ci_v, dsa_v, _hi_v, ok in sorted(pts_data, key=_label_priority):
            nx = (dsa_v - dsa_xlim[0]) / x_span
            ny = (ci_v - ci_ylim[0]) / y_span
            label_str = str(w_num)
            lw = (len(label_str) * 4.2 + 2.5) * pt_to_nx
            lh = 7.5 * pt_to_ny

            if not ok:
                candidates = [
                    (4.0, 2.5, "left", "bottom"),
                    (4.0, -3.5, "left", "top"),
                    (-4.0, 2.5, "right", "bottom"),
                    (-4.0, -3.5, "right", "top"),
                ]
                min_dx, min_dy = 0.042, 0.034
                pad_x, pad_y = 0.008, 0.008
            else:
                candidates = [
                    (4.0, 2.5, "left", "bottom"),
                    (-4.0, -3.5, "right", "top"),
                    (4.0, -3.5, "left", "top"),
                    (-4.0, 2.5, "right", "bottom"),
                ]
                min_dx, min_dy = 0.056, 0.044
                pad_x, pad_y = 0.012, 0.012

            chosen = None
            fallback = None
            for ox, oy, ha_lbl, va_lbl in candidates:
                x0 = nx + ox * pt_to_nx if ha_lbl == "left" else nx + ox * pt_to_nx - lw
                y0 = ny + oy * pt_to_ny if va_lbl == "bottom" else ny + oy * pt_to_ny - lh
                box = (x0, y0, x0 + lw, y0 + lh)
                cx = 0.5 * (box[0] + box[2])
                cy = 0.5 * (box[1] + box[3])

                if not (0.012 <= box[0] and box[2] <= 0.988 and 0.018 <= box[1] and box[3] <= 0.982):
                    continue
                if _boxes_overlap(box, legend_box, 0.004, 0.004):
                    continue
                if any(_boxes_overlap(box, bb, 0.005, 0.006) for bb in breed_label_boxes):
                    continue
                if any(_boxes_overlap(box, pb, pad_x, pad_y) for pb in placed_boxes):
                    continue
                if any(abs(cx - px) < min_dx and abs(cy - py) < min_dy for px, py in placed_centers):
                    continue

                hits_other_dot = any(
                    other_wn != w_num
                    and (box[0] - 0.008 <= onx <= box[2] + 0.008)
                    and (box[1] - 0.012 <= ony <= box[3] + 0.012)
                    for other_wn, onx, ony in all_pts_norm
                )
                if not hits_other_dot:
                    chosen = (ox, oy, ha_lbl, va_lbl, box, cx, cy)
                    break
                if not ok and fallback is None:
                    fallback = (ox, oy, ha_lbl, va_lbl, box, cx, cy)

            selected = chosen or fallback
            if selected is not None:
                ox, oy, ha_lbl, va_lbl, box, cx, cy = selected
                placed_boxes.append(box)
                placed_centers.append((cx, cy))
                ax_2d_dsa.annotate(
                    label_str, (dsa_v, ci_v),
                    textcoords="offset points", xytext=(ox, oy),
                    ha=ha_lbl, va=va_lbl,
                    fontsize=6.4,
                    color="#7f1d1d" if not ok else "#222222",
                    fontweight="semibold" if not ok else "normal",
                    zorder=6,
                )

    ax_2d_dsa.axvline(0.0, color="#666666", linestyle=":", linewidth=1.0)
    ax_2d_dsa.set_title("2D-Карта породности: DsA (°) ↔ CI", fontsize=10, fontweight="bold", color="#222222")
    ax_2d_dsa.set_xlabel("Дискоидальное смещение DsA (°)", fontsize=8.5)
    ax_2d_dsa.set_ylabel("Кубитальный индекс CI", fontsize=8.5)
    ax_2d_dsa.tick_params(labelsize=8)
    ax_2d_dsa.grid(True, linestyle="--", alpha=0.3)
    ax_2d_dsa.legend(loc="upper left", fontsize=7.0, ncol=2, framealpha=0.88)

    ax_2d_hi.set_title("Карта: HI ↔ CI", fontsize=10, fontweight="bold", color="#222222")
    ax_2d_hi.set_xlabel("Гантельный индекс HI", fontsize=8.5)
    ax_2d_hi.set_ylabel("CI", fontsize=8.5)
    ax_2d_hi.tick_params(labelsize=8)
    ax_2d_hi.grid(True, linestyle="--", alpha=0.3)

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
        "Шкала Карташова v2.5 (макс. 18): 17-18 Элита (родоначальница)  |  15-16 Репродуктор  |  10-14 Селекция  |  5-9 Пользовательная  |  <5 Не пригодна"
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
