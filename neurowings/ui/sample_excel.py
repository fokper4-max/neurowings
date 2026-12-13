"""Дополнительный лист экспорта с числовыми долями и границами Уилсона."""
from ..core.constants import format_breed_ru
from ..core.sample_stats import OVERLAP_NOTE, SAMPLING_NOTE, sample_match


def add_reference_sheet(workbook, result):
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    matches = [(key, sample_match(result, key)) for key in result.breed_counts]
    if not any(m for _, m in matches):
        return
    sheet = workbook.create_sheet("Эталоны")
    titles = ("Код", "Эталон", "В границах", "Измерено", "Доля",
              "Уилсон 95% от", "Уилсон 95% до", "Перекрытие", "Выбран")
    for col, (name, width) in enumerate(zip(titles, (19, 35, 15, 14, 12, 18, 18, 17, 12)), 1):
        sheet.column_dimensions[get_column_letter(col)].width = width
        cell = sheet.cell(1, col, name)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="185249")
    sheet.freeze_panes = "C2"
    for key, m in matches:
        if m is None:
            continue
        row = sheet.max_row + 1
        for col, value in enumerate((key, format_breed_ru(key)), 1):
            sheet.cell(row, col, value).data_type = "s"
        sheet.cell(row, 3, m.matched)
        sheet.cell(row, 4, m.n)
        for col, value in enumerate((m.pct, m.low, m.high, m.overlap), 5):
            sheet.cell(row, col, value / 100).number_format = "0.0%"
        if key == result.eval_breed:
            sheet.cell(row, 9, "Да")
            for cell in sheet[row]:
                cell.fill = PatternFill("solid", fgColor="E3F3EE")
    sheet.auto_filter.ref = sheet.dimensions
    for note in ("Учтены три промера без дополнительных допусков. Одно крыло может подходить нескольким эталонам.",
                 SAMPLING_NOTE, OVERLAP_NOTE):
        row = sheet.max_row + 1
        sheet.merge_cells(start_row=row, start_column=1, end_row=row, end_column=len(titles))
        sheet.cell(row, 1, note).alignment = Alignment(wrap_text=True, vertical="center")
        sheet.row_dimensions[row].height = 40
