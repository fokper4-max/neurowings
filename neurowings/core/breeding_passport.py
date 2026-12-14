"""Две страницы A4: происхождение семьи и хозяйственная оценка."""
from __future__ import annotations

import hashlib
import math
import os
import tempfile
from pathlib import Path
from datetime import date
import textwrap

from .apiary_db import ApiaryDB, compute_bonitation_360
from .constants import APP_VERSION
from .passport_verify import _canonical_bytes, build_passport_verify_url, encode_passport_token, make_qr_matrix


def _clean(value):
    return ' '.join(str(value if value is not None else 'нет данных').translate(
        {0x2014: '-', 0x2013: '-'}).split()).replace('None', 'нет данных')


def _qr_payload(colony, morpho):
    day = str(morpho.get('measured_date') or '')[:10]
    try:
        if date.fromisoformat(day).isoformat() != day:
            day = date.today().isoformat()
    except ValueError:
        day = date.today().isoformat()
    payload = dict(v=1, ver=str(APP_VERSION), dt=day, fam=_clean(colony['name'])[:64],
                   br=_clean(morpho['eval_breed'] or '') or 'Hybrid')
    try:
        payload.update(sc=int(morpho['total_score']), mx=int(morpho['max_score']),
                       n=int(morpho['sample_size']))
        for key, precision in (('ci', 3), ('dsa', 2), ('hi', 3)):
            values = [float(morpho[f'{key}_{stat}']) for stat in ('mean', 'std')]
            if not all(math.isfinite(value) for value in values):
                return None
            payload[key] = [round(value, precision) for value in values]
    except (TypeError, ValueError, OverflowError):
        # В старых записях может отсутствовать промер. Не подставляем ноль в паспорт.
        return None
    suffix = hashlib.sha256(_canonical_bytes(payload)).hexdigest()[:8].upper()
    payload['id'] = f"NW-{day.replace('-', '')}-{suffix}"
    return payload


def _fmt_float(val, digits=2, default="-"):
    try:
        number = float(val)
    except (TypeError, ValueError, OverflowError):
        return default
    return f"{number:.{digits}f}" if math.isfinite(number) else default


def _font():
    """Найти кириллицу: DejaVu, Liberation или Arial."""
    from matplotlib import font_manager as fm
    for family in ('DejaVu Sans', 'Liberation Sans', 'Arial'):
        try:
            return fm.FontProperties(fname=fm.findfont(
                fm.FontProperties(family=family), fallback_to_default=False))
        except (ValueError, OSError):
            continue
    raise RuntimeError('Не найден шрифт с русскими буквами. Установите DejaVu Sans.')


def _check_target(target):
    if target.is_symlink():
        raise FileExistsError('Нельзя сохранять паспорт поверх ссылки')
    if target.exists():
        if target.suffix.lower() != '.pdf' or not target.is_file():
            raise FileExistsError('Нельзя заменять существующий файл, который не является PDF')
        with target.open('rb') as stream:
            if stream.read(5) != b'%PDF-':
                raise FileExistsError('Файл с расширением PDF содержит другие данные')


def generate_breeding_passport_360_pdf(db: ApiaryDB, colony_id: int,
                                        output_path: str | Path, include_qr: bool = True) -> Path:
    """Сохранить паспорт атомарно. Сканы и исходные промеры не меняются."""
    import matplotlib as mpl
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import Rectangle
    colony = db.get_colony(colony_id)
    if colony is None:
        raise ValueError('Семья не найдена')
    target = Path(output_path)
    _check_target(target)
    history = db.list_morphometry_history(colony_id)
    morpho = history[0] if history else {}
    bonitations = db.list_bonitation_history(colony_id)
    bonitation = bonitations[0] if bonitations else {}
    result = compute_bonitation_360(bonitation, morpho)
    risk = db.assess_inbreeding(colony_id)
    plateau = db.assess_selection_plateau(colony_id)
    pedigree = db.get_pedigree_tree(colony_id, 4)
    font = _font()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=target.parent, suffix='.pdf')
    os.close(fd)
    try:
        pdf = PdfPages(temporary, metadata={'Title': 'Племенной паспорт семьи 360°'})
        width, height = 595.28, 841.89
        figures = []
        fig = None

        def p(text, title=False):
            return _clean(text)

        def section(top, bottom, title, texts):
            fig.patches.append(Rectangle((30 / width, bottom / height),
                (width - 60) / width, (top - bottom) / height,
                fill=False, edgecolor='#cbd5e1', linewidth=.5, transform=fig.transFigure))
            lines = []
            for text in texts:
                lines.extend(textwrap.wrap(_clean(text), width=88, break_long_words=True) or [''])
            available = top - bottom - 34
            line_height = min(12, available / max(len(lines), 1))
            font_size = min(9, line_height * .77)
            fig.text(41 / width, (top - 10) / height, title, va='top',
                     fontproperties=font, fontsize=11, color='#132338')
            fig.text(41 / width, (top - 29) / height, '\n'.join(lines), va='top',
                     fontproperties=font, fontsize=font_size, linespacing=1.25, color='#132338')

        def header(page):
            nonlocal fig
            fig = Figure(figsize=(width / 72, height / 72), facecolor='white')
            figures.append(fig)
            fig.text(30 / width, (height - 40) / height, 'Племенной паспорт семьи 360°',
                     fontproperties=font, fontsize=17, color='#132338')
            fig.text(30 / width, (height - 58) / height,
                     _clean(f'Семья №{colony_id}: {colony["name"]}')[:95], fontproperties=font, fontsize=9)
            fig.text(30 / width, 20 / height,
                     f'NeuroWings | {date.today().isoformat()} | Страница {page} из 2',
                     fontproperties=font, fontsize=8)

        mating = {'free_mated': 'Свободное', 'island': 'Островное',
                  'iom_sdi': 'Искусственное, один трутень', 'iom_mdi': 'Искусственное, несколько трутней'}
        scutum = colony['scutum_width_mm']
        grade = ('нет замера' if scutum is None else 'крупная' if scutum >= 4.6
                 else 'хороший размер' if scutum >= 4.3 else 'пограничный размер' if scutum >= 4 else 'малая')
        header(1)
        section(765, 650, 'Карточка матки', [
            f'Порода по последнему промеру: {morpho.get("eval_breed") or "нет данных"}. Матка №: {colony["queen_number"] or "не указан"}. Год: {colony["queen_year"]}.',
            f'Опалитовая метка: {colony["opalith_color"] or "не указана"}. Скутум: {_fmt_float(scutum)} мм. Категория размера: {grade}. Размер не доказывает племенную ценность.',
            f'Спаривание: {mating.get(colony["mating_type"], "не указано")}. Поколение: {colony["generation_num"]}.'])
        # Последний промер каждого года. Ограничение показано явно.
        years = {}
        for r in history:
            years.setdefault(r['measured_year'], r)
        rows = [['Год', 'N', 'Порода', 'Балл', 'CI', 'DsA', 'HI']]
        for r in list(years.values())[:10]:
            rows.append([str(r['measured_year']), str(r['sample_size']), p(r['eval_breed']),
                         f'{r["total_score"]}/{r["max_score"]}',
                         *[_fmt_float(r.get(k)) for k in ('ci_mean', 'dsa_mean', 'hi_mean')]])
        if len(rows) == 1:
            rows.append(['', '', p('Нет промеров'), '', '', '', ''])
        fig.text(40 / width, 628 / height, 'История морфометрии по годам',
                 fontproperties=font, fontsize=12)
        # Таблица занимает фиксированную область, длинные названия переносятся.
        for row in rows[1:]:
            row[2] = '\n'.join(textwrap.wrap(row[2], 28))
        table_height = min(210, 22 * len(rows))
        table_ax = fig.add_axes([35 / width, (610 - table_height) / height,
                                 (width - 70) / width, table_height / height])
        table_ax.set_axis_off()
        table = table_ax.table(cellText=rows, colWidths=[.08, .06, .30, .10, .15, .15, .16],
                              loc='upper left', cellLoc='left', bbox=[0, 0, 1, 1])
        table.auto_set_font_size(False)
        for (r, col), cell in table.get_celld().items():
            cell.get_text().set_fontproperties(font)
            cell.get_text().set_fontsize(7 if col != 2 else max(1, min(7, 16 / max(1, rows[r][2].count('\n') + 1))))
            cell.set_edgecolor('#cbd5e1')
            cell.set_linewidth(.4)
            if r == 0:
                cell.set_facecolor('#e2e8f0')
        fig.text(40 / width, 385 / height,
                 f'Показан последний промер года: {min(len(years), 10)} из {len(years)} лет. Полная история хранится в базе.',
                 fontproperties=font, fontsize=8)
        if table_height < 140:
            section(610 - table_height - 15, 400, 'Как читать промеры крыла', [
                'N - число крыльев в пробе. CI - кубитальный индекс, отношение двух жилок. DsA - дискоидальное смещение, угол участка крыла. HI - гантельный индекс, ещё одно отношение жилок.',
                'Промеры помогают сравнить внешний облик с породой. Они не показывают, сколько мёда принесёт семья и как она перезимует.',
                'История в таблице относится к одной семье. Смена матки и условия сезона могут менять результат. Записывайте эти события в заметках.'])
        ancestry = []
        for depth, generation in enumerate(pedigree['generations'][1:], 1):
            ancestry.append(f'Колено {depth}: ' + '; '.join(f'{r["name"]} (отец: {r["father_line"] or "неизвестен"})' for r in generation))
        mother = db.get_colony(colony['mother_colony_id']) if colony['mother_colony_id'] else None
        section(370, 245, 'Родословная: мать и отец', [
            f'Мать: {mother["name"] if mother else "неизвестна"}. Отцовская линия: {colony["father_line"] or "неизвестна"}.',
            *(ancestry or ['Предки пока не записаны.']),
            'Текстовая линия не подтверждает происхождение. Циклы: ' + ('есть, проверьте записи' if pedigree['cycles'] else 'не найдены')])
        section(232, 115, 'Инбридинг / Пестрота расплода', [
            f'Риск: {dict(low="низкий", medium="средний", high="высокий")[risk["risk_level"]]}. F_est: {risk["F_est"]}% (приближённо). Пестрота: {risk["brood_spotted_pct"]}%.',
            f'Оценка возможных потерь мёда: {risk["honey_loss_kg_est"]} кг (0,4 кг на 1% F, ориентир по Бёгеру, не прогноз урожая).',
            *risk['alerts'], 'Пестрота сама по себе не доказывает инбридинг.'])
        section(102, 35, 'Селекционное плато 3-5 поколений', [plateau['advice_ru'], plateau['note_ru']])
        header(2)
        section(765, 635, 'Комплексная бонитировка 360°', [
            f'Сезон: {bonitation.get("season_year", "не заполнен")}. Малков: {result["malkov_score"] if result["malkov_score"] is not None else "нет данных"}/35. Класс: {result["malkov_class"]}.',
            f'Борнус: {result["bornus_score"] if result["bornus_score"] is not None else "нет данных"}/100. Морфология до 12, биология до 24, продуктивность до 64.',
            'Рабочая нормировка: порода 1-5 из промера 0-18; биология пропорциональна трём оценкам 1-5. Мёд: 64 балла при среднем урожае пасеки, выше - потолок 64.',
            'Племенной класс не присваивается, пока не заполнены все семь признаков.'])
        section(622, 470, 'Зимовка, характер и мёд', [
            f'Зимовка: {bonitation.get("wintering_score")}/5. Весеннее развитие: {bonitation.get("spring_dev_score")}/5. Яйцекладка: {bonitation.get("egg_laying_score")}/5.',
            f'Неройливость: {bonitation.get("non_swarming_score")}/5. Миролюбие: {bonitation.get("gentleness_score")}/5. Порода: {result["scores"]["breed_score_5"]}/5.',
            f'Мёд семьи: {bonitation.get("honey_kg")} кг. Среднее пасеки: {bonitation.get("apiary_avg_honey_kg")} кг.',
            'Медовый балл 1-5: ниже 60%, 80%, 100%, 120% среднего и от 120%. Сравнивайте семьи в одинаковых условиях.'])
        section(457, 300, 'Устойчивость к клещу и очистка расплода', [
            f'Смыв клеща: {bonitation.get("varroa_wash_pct")}% (ориентир не выше 3%).',
            f'Pin-test: очистка проколотых 50 ячеек за 6 часов: {bonitation.get("pin_test_6h_pct")}% (нужно больше 90%).',
            f'VSH/SMR: подавление размножения клеща: {bonitation.get("vsh_smr_pct")}%. {result["vsh_label"]}. Больше 75% - племенной ориентир; 40-60% - хорошо.',
            f'Повторное запечатывание заражённых ячеек: {bonitation.get("recapping_inf_pct")}%.',
            'Эти пробы не заменяют осмотр семьи и план борьбы с клещом. Отсутствующий замер не считается хорошим результатом.'])
        section(287, 205, 'Проверка: не выбираем только по крыльям',
                result['alerts'] or ['Явного перекоса по заполненным показателям не найдено. Перед выводом маток оцените зимовку, характер, расплод и мёд.'])
        section(192, 80, 'Вывод и план пчеловода', [risk['advice_ru'],
            '1. Заполните пропуски и повторите тревожные пробы. 2. Сравните урожай с пасекой за тот же сезон. 3. Проверьте родство перед спариванием.',
            plateau['advice_ru'],
            'Паспорт помогает вести записи. Он не является генетической экспертизой или официальным племенным свидетельством.'])
        if include_qr and morpho:
            payload = _qr_payload(colony, morpho)
            matrix = None
            if payload is None:
                fig.text(40 / width, 49 / height, 'Для QR заполните баллы и промеры крыльев.',
                         fontproperties=font, fontsize=7)
            else:
                matrix = make_qr_matrix(build_passport_verify_url(encode_passport_token(payload)))
            if matrix is not None:
                # На странице отводим под код до 62 пунктов и сохраняем целые
                # клетки при растеризации с разрешением 720 точек на дюйм.
                cells = matrix.shape[0]
                dots = min(8, max(1, 620 // cells))
                side = cells * dots / 10
                # Над кодом оставляем 6 пунктов до рамки заключения, в том числе для белого поля.
                left, top = round(width - 30 - side, 1), round(height - 74, 1)
                ax = fig.add_axes([left / width, 1 - (top + side) / height, side / width, side / height])
                pixels = matrix.repeat(8, axis=0).repeat(8, axis=1)
                ax.imshow(pixels, cmap='gray', vmin=0, vmax=255, interpolation='none')
                ax.set_axis_off()
                fig.text(40 / width, 49 / height, 'QR содержит последний промер крыльев, без подписи.',
                         fontproperties=font, fontsize=7)
                fig.text(40 / width, 38 / height, 'Хозяйственная оценка и родословная в QR не входят.',
                         fontproperties=font, fontsize=7)
        with mpl.rc_context({'pdf.fonttype': 42, 'text.parse_math': False}):
            try:
                for page in figures:
                    pdf.savefig(page)
            finally:
                pdf.close()
        _check_target(target)
        os.replace(temporary, target)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return target
