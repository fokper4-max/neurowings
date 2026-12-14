"""Offline batch recognition, reproducible overlay export, and smoke-export diagnostics."""
import argparse
import hashlib
import inspect
import json
import math
import os
import sys
import tempfile
import traceback
from pathlib import Path


def run_smoke_export(output_dir: str) -> int:
    """Self-test for analysis (18-score Carnica), PDF passport, Excel export, certifi, and keyring.

    Does not load torch/ML model weights and does not create a PyQt5 QApplication.
    """
    try:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        from .core.calculations import identify_breed
        from .core.colony_analysis import ColonyAnalysisService, analyze_colony
        from .core.data_models import Wing, WingAnalysis, WingPoint
        from .core.pdf_passport import generate_apiary_pdf_book, generate_pdf_passport

        # 1. Create 12 synthetic reference Carnica wings with real points and WingAnalysis
        base_points = [
            (1161.0, 2838.0),
            (1810.0, 2789.0),
            (1430.0, 2787.0),
            (1244.0, 2791.0),
            (1422.0, 2668.0),
            (1506.0, 2623.0),
            (1556.0, 2628.0),
            (1404.0, 2497.0),
        ]
        wings = []
        for i in range(12):
            ci = round(2.82 + (i % 4) * 0.04, 4)
            dsa = round(3.40 + (i % 3) * 0.35 + (i // 4) * 0.15, 4)
            hi = round(1.050 + ((i * 2 + 1) % 5) * 0.010, 4)
            breeds, idx_valid = identify_breed(ci, dsa, hi)
            dx = float((i % 4) * 20)
            dy = float((i // 4) * 20)
            pts = [WingPoint(x + dx, y + dy) for x, y in base_points]
            wing = Wing(
                points=pts,
                analysis=WingAnalysis(
                    is_valid=True,
                    CI=ci,
                    DsA=dsa,
                    HI=hi,
                    breeds=breeds,
                    index_valid=idx_valid,
                    is_identified=len(breeds) > 0,
                ),
                is_enabled=True,
            )
            wings.append(wing)

        if hasattr(ColonyAnalysisService, "analyze_colony"):
            res = ColonyAnalysisService.analyze_colony(
                wings, target_breed="Carnica", reanalyze_wings=False
            )
        else:
            res = analyze_colony(
                wings, target_breed="Carnica", reanalyze_wings=False
            )

        assert res.max_possible_score == 18, (
            f"Expected max_possible_score == 18, got {res.max_possible_score}"
        )
        assert res.total_score == 18, (
            f"Expected total_score == 18, got {res.total_score}"
        )

        # 2. Generate PDF passport with cyrillic sample_name and subtitle
        pdf_path = out / "smoke_passport.pdf"
        subtitle_text = "Объединено 3 скана: 8-0000.PNG, 8-0001.PNG, 8-0002.PNG"
        pdf_sig = inspect.signature(generate_pdf_passport)
        pdf_params = list(pdf_sig.parameters.keys())
        pdf_kwargs = {"sample_name": "Улей №8 - Тест"}
        if "subtitle" in pdf_sig.parameters:
            pdf_kwargs["subtitle"] = subtitle_text
        if "target_breed" in pdf_sig.parameters:
            pdf_kwargs["target_breed"] = "Carnica"

        if "analysis_result" in pdf_sig.parameters and pdf_params[:1] != ["analysis_result"]:
            pdf_kwargs["analysis_result"] = res
            generate_pdf_passport(wings, str(pdf_path), **pdf_kwargs)
        elif pdf_params[:2] in (["res", "wings"], ["result", "wings"], ["analysis_result", "wings"]):
            generate_pdf_passport(res, wings, str(pdf_path), **pdf_kwargs)
        else:
            generate_pdf_passport(wings, str(pdf_path), **pdf_kwargs)

        assert pdf_path.exists(), f"PDF passport not created: {pdf_path}"
        pdf_size = pdf_path.stat().st_size
        assert pdf_size > 5000, f"PDF passport is too small: {pdf_size} bytes"
        pdf_header = pdf_path.read_bytes()[:5]
        assert pdf_header == b"%PDF-", f"Invalid PDF header: {pdf_header!r}"

        book_path = generate_apiary_pdf_book(
            [
                {"name": "Улей №8", "data": wings, "result": res, "queen_number": "8"},
                {"name": "Улей №9", "data": wings[::2], "queen_number": "9", "comb_age": "light"},
            ],
            out / "smoke_apiary_passports.pdf",
            target_breed="Carnica",
        )
        book_size = book_path.stat().st_size
        with book_path.open("rb") as book:
            assert book.read(5) == b"%PDF-", "В сборнике нет заголовка PDF."
        assert book_size > 5 * 1024, "Сборник паспортов меньше 5 КБ."

        # 3. Generate and read back Excel workbook with styles and cyrillic text
        import openpyxl
        from openpyxl.styles import Font, PatternFill

        xlsx_path = out / "smoke_analysis.xlsx"
        expected_cell = "Улей №8 - Карника"
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Анализ"
        ws["A1"] = expected_cell
        ws["A1"].font = Font(name="Calibri", size=12, bold=True, color="FFFFFF")
        ws["A1"].fill = PatternFill(start_color="2C5AA0", end_color="2C5AA0", fill_type="solid")
        ws["B1"] = res.total_score
        ws["C1"] = res.max_possible_score
        wb.save(str(xlsx_path))
        wb.close()

        wb_loaded = openpyxl.load_workbook(str(xlsx_path))
        try:
            loaded_val = wb_loaded["Анализ"]["A1"].value
            assert loaded_val == expected_cell, (
                f"Excel cell mismatch: expected {expected_cell!r}, got {loaded_val!r}"
            )
            assert wb_loaded["Анализ"]["B1"].value == 18
            assert wb_loaded["Анализ"]["C1"].value == 18
        finally:
            wb_loaded.close()
        xlsx_size = xlsx_path.stat().st_size
        assert xlsx_size > 0, f"Excel file is empty: {xlsx_path}"

        # 4. Verify certifi CA bundle and keyring availability
        import certifi

        ca_bundle = Path(certifi.where())
        assert ca_bundle.exists(), f"certifi CA bundle missing: {ca_bundle}"

        keyring_status = "ok"
        try:
            import keyring  # noqa: F401
            if sys.platform == "win32":
                import keyring.backends.Windows  # noqa: F401
                keyring_status = "ok (Windows)"
        except ImportError as exc:
            if sys.platform == "win32" or getattr(sys, "frozen", False):
                raise
            keyring_status = f"skipped_non_frozen_dev ({exc})"

        payload = {
            "ok": True,
            "wings": len(wings),
            "total_score": res.total_score,
            "max_possible_score": res.max_possible_score,
            "pdf_path": str(pdf_path),
            "pdf_size": pdf_size,
            "book_path": str(book_path),
            "book_size": book_size,
            "xlsx_path": str(xlsx_path),
            "xlsx_size": xlsx_size,
            "certifi_bundle": str(ca_bundle),
            "keyring": keyring_status,
        }
        print(json.dumps(payload, ensure_ascii=False), flush=True)
        return 0
    except Exception:
        traceback.print_exc()
        return 1


def _excel_measurements(data, result):
    if result.drone_result is None:
        for number in result.wing_numbers_valid:
            analysis = data.wings[number - 1].analysis
            yield [number, analysis.CI, analysis.DsA, analysis.HI]
        return

    from .core.drone_analysis import _number

    # Для оценки трутня достаточно CI. Остальные промеры могут отсутствовать.
    for number, wing in enumerate(data.wings, 1):
        analysis = wing.analysis
        if not wing.is_enabled or wing.template_points_pending or not analysis or not analysis.is_valid:
            continue
        ci = _number(analysis.CI)
        if ci is not None and ci > 0:
            yield [number, ci, _number(analysis.DsA), _number(analysis.HI)]


def _write_analysis_excel(path, name, data, result, opts):
    from openpyxl import Workbook
    from .core.calculations import P4_STYLE_SHORT_LABELS

    wb = Workbook()
    try:
        sheet = wb.active
        sheet.title = "Анализ"
        drone = result.drone_result
        sample = drone if drone is not None else result
        reference = ("Сравнение", drone.reference_label) if drone else ("Порода", result.eval_breed_ru)
        fields = [("Семья", name), reference]
        if drone is not None:
            fields.append(("Каста", "Трутни"))
        else:
            fields.extend([
                ("Итоговый балл", result.total_score),
                ("Максимальный балл", result.max_possible_score),
                ("Соответствие породе", result.breed_match_pct / 100),
            ])
        fields.extend([
            ("Измерено крыльев", result.assessment_count),
            ("Заключение", sample.verdict_title),
            ("Точка 4", P4_STYLE_SHORT_LABELS[opts.p4_style]),
        ])
        if drone is None:
            fields.extend([
                ("Режим семьи", "Свободноспаренная" if opts.mating_mode == "free_mated" else "Чистопородная"),
                ("Шкала п.6", "5 баллов от 90%" if opts.score_mode == "threshold_90" else "«Порода по крыльям» v.2.5"),
            ])
        for label, value in fields:
            sheet.append([label, value])
            cell = sheet.cell(sheet.max_row, 2)
            if isinstance(value, str):
                cell.data_type = "s"
            elif label == "Соответствие породе":
                cell.number_format = "0.0%"
        sheet.append([])
        sheet.append(["Показатель", "Среднее", "Минимум", "Максимум"])
        for label, stats in (("Кубитальный индекс", sample.ci),
                             ("Дискоидальное смещение, °", sample.dsa),
                             ("Гантельный индекс", sample.hi)):
            sheet.append([label, stats.mean, stats.min_val, stats.max_val] if stats.values else [label])
        for column, width in (("A", 33), ("B", 60), ("C", 15), ("D", 15)):
            sheet.column_dimensions[column].width = width

        measurements = wb.create_sheet("Крылья")
        measurements.append(["Номер крыла", "Кубитальный индекс", "Дискоидальное смещение, °", "Гантельный индекс"])
        for row in _excel_measurements(data, result):
            measurements.append(row)
        measurements.freeze_panes = "A2"
        for column in "ABCD":
            measurements.column_dimensions[column].width = 27
        wb.save(path)
    finally:
        wb.close()


def _publish_files(paths, output):
    """Опубликовать готовый комплект без замены существующих файлов."""
    created = []
    try:
        for path in paths:
            destination = output / path.name
            try:
                os.link(path, destination)
            except FileExistsError:
                raise
            except OSError:
                # Для дисков без жёстких ссылок резервируем имя перед переносом.
                destination.open("xb").close()
                created.append(destination)
                os.replace(path, destination)
            else:
                created.append(destination)
    except BaseException:
        for destination in created:
            destination.unlink(missing_ok=True)
        raise


def _write_recognition_result(photo, output, wings, opts):
    from PIL import Image, ImageDraw, ImageFont

    from .core.colony_analysis import analyze_colony
    from .core.data_models import ImageData
    from .core.image_io import read_image_dpi, read_rgb
    from .core.tps_io import save_tps_from_image

    output.mkdir(parents=True, exist_ok=True)
    rgb = read_rgb(photo)
    dpi = read_image_dpi(photo)
    wings.sort(key=lambda wing: (round(wing.get_center()[1] / 400), wing.get_center()[0]))
    normalized_name = f"{photo.stem}-normalized.jpg"
    overlay_name = f"{photo.stem}-points.jpg"
    data = ImageData(
        output / normalized_name, wings=wings, width=rgb.shape[1], height=rgb.shape[0],
        dpi=dpi, caste=opts.caste,
        is_mirrored=bool(wings and getattr(wings[0], "is_mirrored", False)),
    )
    for wing in wings:
        if opts.p4_style != "balanced" and wing.apply_p4_style(opts.p4_style):
            # Без модели уточнения активные координаты читаются из points_yolo.
            if wing.point_sources[3] == "yolo" and len(wing.points_yolo) > 3:
                wing.points_yolo[3].x = wing.points[3].x
                wing.points_yolo[3].y = wing.points[3].y
        wing.analyze(image_height=data.height, image_width=data.width, image_dpi=dpi)
    rows = [wing.get_active_points() for wing in wings]
    result = analyze_colony(
        data, reanalyze_wings=False, breed_score_mode=opts.score_mode,
        mating_mode=opts.mating_mode, caste=opts.caste, science_mode=opts.science_cva,
    )
    if (opts.pdf or opts.xlsx) and not result.assessment_count:
        raise ValueError("Для отчёта нужны крылья с готовыми измерениями.")
    report_paths = {}
    passport_fields = dict(
        caste=opts.caste, drone_summary=result.drone_result,
        multivariate_summary=result.multivariate_result,
    )
    scutum_width_mm = getattr(opts, "scutum_width_mm", None)
    if scutum_width_mm is not None:
        data.scutum_width_mm = scutum_width_mm
        passport_fields["scutum_width_mm"] = scutum_width_mm

    with tempfile.TemporaryDirectory(dir=output) as staging:
        staging = Path(staging)
        normalized = staging / normalized_name
        Image.fromarray(rgb).save(normalized, quality=98)
        tps_path = normalized.with_suffix(".tps")
        save_tps_from_image(data, tps_path)
        (staging / "points.json").write_text(json.dumps(rows, default=float), encoding="utf-8")

        overlay = Image.fromarray(rgb)
        draw = ImageDraw.Draw(overlay)
        try:
            point_font = ImageFont.load_default(size=22)
            wing_font = ImageFont.load_default(size=46)
        except TypeError:
            point_font = wing_font = ImageFont.load_default()
        for i, points in enumerate(rows, 1):
            if not points:
                continue
            for j, (x, y) in enumerate(points, 1):
                draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill="red")
                draw.text((x + 4, y - 16), str(j), fill="blue", font=point_font)
            cx = sum(x for x, _ in points) / len(points)
            cy = sum(y for _, y in points) / len(points)
            draw.text((cx, cy - 120), f"[{i}]", fill="blue", font=wing_font, stroke_width=1, stroke_fill="white")
        overlay.save(staging / overlay_name, quality=95)

        if opts.pdf:
            from .core.pdf_passport import generate_pdf_passport
            pdf = staging / "passport.pdf"
            generate_pdf_passport(data, pdf, sample_name=photo.stem, analysis_result=result,
                                  p4_style=opts.p4_style, **passport_fields)
            report_paths["pdf"] = str(output / pdf.name)
        if opts.xlsx:
            xlsx = staging / "analysis.xlsx"
            _write_analysis_excel(xlsx, photo.stem, data, result, opts)
            report_paths["xlsx"] = str(output / xlsx.name)
        _publish_files(staging.iterdir(), output)

    report = {"source": str(photo), "output": str(output), "wings": len(wings),
              "points": sum(map(len, rows)), "summary": result.to_summary_dict(), **report_paths}
    if wings and getattr(wings[0], "recovery_method", ""):
        report["recovery_method"] = wings[0].recovery_method
        report["review_recommended"] = True
    entry = {"name": photo.stem, "data": data, "result": result, **passport_fields}
    return report, entry


def main(args=None):
    parser = argparse.ArgumentParser(description="Распознавание крыльев на одном скане или в папке.")
    parser.add_argument("--recognize", type=Path, metavar="СКАН_ИЛИ_ПАПКА")
    parser.add_argument("--legacy-landmarks", action="store_true",
                        help="Расставлять точки способом версии 2.8.5 без дополнительного уточнения.")
    parser.add_argument("--output", type=Path, metavar="ПАПКА_РЕЗУЛЬТАТОВ")
    parser.add_argument("--power-mode", default="auto", choices=["auto", "ultra_quality", "turbo_speed", "eco"])
    parser.add_argument("--pdf", action="store_true", help="Сохранить паспорт каждой семьи и сборник для нескольких сканов.")
    parser.add_argument("--scutum-width-mm", type=float, default=None, metavar="ММ",
                        help="Ширина скутума матки в мм для PDF-паспорта.")
    parser.add_argument("--xlsx", action="store_true", help="Сохранить таблицу измерений каждой семьи в Excel.")
    parser.add_argument("--p4-style", default="balanced", choices=["balanced", "kartashov_axes", "cbeewing_inner"],
                        help="Способ постановки точки 4 на крыле.")
    parser.add_argument("--mating-mode", default="purebred", choices=["purebred", "free_mated"],
                        help="Режим оценки семьи по типу спаривания матки.")
    parser.add_argument("--score-mode", default="excel_strict", choices=["excel_strict", "threshold_90"],
                        help="Шкала оценки соответствия породе.")
    parser.add_argument("--caste", choices=["worker", "drone"], default="worker",
                        help="Анализ рабочих пчёл или трутней.")
    parser.add_argument("--science-cva", action="store_true", default=False,
                        help="Добавить научную оценку по расстоянию Махаланобиса.")
    parser.add_argument("--license-status", action="store_true", default=False,
                        help="Вывести статус тарифа и лимита ИИ в JSON.")
    opts = parser.parse_args(args)
    if opts.scutum_width_mm is not None and (
        not math.isfinite(opts.scutum_width_mm) or not (0.01 <= opts.scutum_width_mm <= 20.0)
    ):
        parser.error("Параметр --scutum-width-mm должен быть числом от 0.01 до 20 мм.")

    from .core.licensing import LicenseManager

    license_manager = LicenseManager()
    if opts.license_status:
        print(json.dumps(license_manager.get_status(), ensure_ascii=False), flush=True)
        return 0
    for requested, feature in (
        (opts.caste == "drone", "drone_mode"),
        (opts.science_cva, "mahalanobis_cva"),
        (opts.scutum_width_mm is not None, "scutum_caliper"),
    ):
        if requested:
            allowed, message = license_manager.check_feature(feature)
            if not allowed:
                parser.error(message)
    missing = [flag for flag, value in (("--recognize", opts.recognize), ("--output", opts.output))
               if value is None]
    if missing:
        parser.error(f"Укажите обязательные параметры: {', '.join(missing)}")

    from .core.constants import ALLOWED_IMAGE_EXTENSIONS, APP_VERSION

    source = opts.recognize.resolve()
    output = opts.output.resolve()
    is_batch = source.is_dir()
    if is_batch:
        if source == output:
            parser.error("Для результатов выберите отдельную папку.")
        photos = sorted(
            photo for photo in source.rglob("*")
            if photo.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS
            and not photo.is_symlink() and photo.is_file()
            and not (output.is_relative_to(source) and photo.is_relative_to(output))
        )
    else:
        photos = [source] if source.is_file() else []
    if not photos:
        parser.error(f"Не найдено снимков для обработки: {source}")
    make_book = opts.pdf and is_batch and len(photos) > 1
    if make_book:
        allowed, message = license_manager.check_feature("batch_pdf_book")
        if not allowed:
            parser.error(message)
    book_path = output / "apiary_passports.pdf"
    if make_book and book_path.exists():
        parser.error(f"Сборник уже существует. Выберите другую папку результатов: {book_path}")

    import torch
    from ultralytics import YOLO

    from .core.hardware_profiler import HardwareProfiler
    from .core.breed_standards import load_custom_breed_standards
    from .core.image_io import validate_image
    from .core.models import load_stage2_model, load_subpixel_model, load_stage2_portable_model
    from .workers.processing import ProcessingWorker

    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    models = Path(os.environ.get("NEUROWINGS_MODELS_DIR", str(root / "models")))
    manifest = json.loads((Path(__file__).parent / "core/model_manifest.json").read_text(encoding="utf-8"))
    for name in ("yolo_detect_best.pt", "yolo_pose_best.pt"):
        if hashlib.sha256((models / name).read_bytes()).hexdigest() != manifest[name]:
            raise ValueError(f"Контрольная сумма модели не совпала: {name}")
    profile = HardwareProfiler.apply_profile(opts.power_mode)
    device = torch.device(profile.device if profile.device in ("cuda", "mps") else "cpu")
    detector = YOLO(str(models / "yolo_detect_best.pt"))
    pose = YOLO(str(models / "yolo_pose_best.pt"))
    stage2_path = models / "stage2_best.pth"
    subpixel_path = models / "subpixel_best.pth"
    portable_path = models / "stage2_portable.pth"
    stage2 = load_stage2_model(stage2_path, device) if stage2_path.exists() else None
    subpixel = load_subpixel_model(subpixel_path, device) if subpixel_path.exists() else None
    portable = load_stage2_portable_model(portable_path, device) if portable_path.exists() else None

    load_custom_breed_standards()
    report = []
    entries = []
    for photo in photos:
        try:
            validate_image(photo)
            worker = ProcessingWorker(
                [photo], detector, pose, stage2, device,
                model_subpixel=subpixel, model_stage2_portable=portable,
                enable_refinement=True, compute_profile=profile,
                local_refinement=not opts.legacy_landmarks,
            )
            result = {}
            errors = []
            worker.finished.connect(result.update)
            worker.error.connect(errors.append)
            worker.run()
            if errors or str(photo) not in result:
                raise RuntimeError(errors[0] if errors else "Нет результата обработки.")
            result_dir = output / photo.relative_to(source) if is_batch else output
            row, entry = _write_recognition_result(photo, result_dir, result[str(photo)], opts)
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            print(f"Ошибка обработки «{photo.name}»: {exc}", file=sys.stderr, flush=True)
            continue
        report.append(row)
        if make_book:
            entries.append(entry)

    if is_batch:
        payload = {
            "version": APP_VERSION,
            "processed": len(report),
            "failed": len(photos) - len(report),
            "wings": sum(item["wings"] for item in report),
            "points": sum(item["points"] for item in report),
            "files": report,
        }
        if entries:
            from .core.pdf_passport import generate_apiary_pdf_book
            try:
                with tempfile.TemporaryDirectory(dir=output) as staging:
                    book = generate_apiary_pdf_book(entries, Path(staging) / book_path.name,
                                                    breed_score_mode=opts.score_mode,
                                                    mating_mode=opts.mating_mode, p4_style=opts.p4_style)
                    _publish_files([book], output)
                payload["apiary_pdf"] = str(book_path)
            except (OSError, ValueError, RuntimeError, ImportError) as exc:
                print(f"Ошибка создания сборника: {exc}", file=sys.stderr, flush=True)
                print(json.dumps(payload, ensure_ascii=False), flush=True)
                return 1
    elif report:
        payload = {"wings": report[0]["wings"], "points": report[0]["points"], "version": APP_VERSION}
        for key in ("pdf", "xlsx", "summary", "recovery_method", "review_recommended"):
            if key in report[0]:
                payload[key] = report[0][key]
    else:
        return 1
    print(json.dumps(payload, ensure_ascii=False), flush=True)
    return int(len(report) != len(photos))


if __name__ == "__main__":
    sys.exit(main())
