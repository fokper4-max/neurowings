"""Offline batch recognition, reproducible overlay export, and smoke-export diagnostics."""
import argparse
import hashlib
import inspect
import json
import os
import shutil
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
        from .core.pdf_passport import generate_pdf_passport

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

def _write_recognition_result(photo, output, wings):
    from PIL import Image, ImageDraw, ImageFont

    from .core.data_models import ImageData
    from .core.image_io import read_rgb
    from .core.tps_io import save_tps_from_image

    output.mkdir(parents=True, exist_ok=True)
    rgb = read_rgb(photo)
    wings.sort(key=lambda wing: (round(wing.get_center()[1] / 400), wing.get_center()[0]))
    rows = [wing.get_active_points() for wing in wings]
    normalized_name = f"{photo.stem}-normalized.jpg"
    overlay_name = f"{photo.stem}-points.jpg"

    with tempfile.TemporaryDirectory(dir=output) as staging:
        staging = Path(staging)
        normalized = staging / normalized_name
        Image.fromarray(rgb).save(normalized, quality=98)
        data = ImageData(normalized, wings=wings, width=rgb.shape[1], height=rgb.shape[0])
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

        created = []
        try:
            for name in (normalized_name, tps_path.name, "points.json", overlay_name):
                destination = output / name
                with (staging / name).open("rb") as source, destination.open("xb") as target:
                    created.append(destination)
                    shutil.copyfileobj(source, target)
        except OSError:
            for destination in created:
                destination.unlink()
            raise

    return len(wings), sum(map(len, rows))


def main(args=None):
    parser = argparse.ArgumentParser(description="Распознавание крыльев на одном скане или в папке.")
    parser.add_argument("--recognize", required=True, type=Path, metavar="СКАН_ИЛИ_ПАПКА")
    parser.add_argument("--output", required=True, type=Path, metavar="ПАПКА_РЕЗУЛЬТАТОВ")
    parser.add_argument("--power-mode", default="auto", choices=["auto", "ultra_quality", "turbo_speed", "eco"])
    opts = parser.parse_args(args)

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

    import torch
    from ultralytics import YOLO

    from .core.hardware_profiler import HardwareProfiler
    from .core.image_io import validate_image
    from .core.models import load_stage2_model, load_subpixel_model, load_stage2_portable_model
    from .workers.processing import ProcessingWorker

    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    models = Path(os.environ.get("NEUROWINGS_MODELS_DIR", str(root / "models")))
    manifest = json.loads((Path(__file__).parent / "core/model_manifest.json").read_text())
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

    report = []
    for photo in photos:
        try:
            validate_image(photo)
            worker = ProcessingWorker(
                [photo], detector, pose, stage2, device,
                model_subpixel=subpixel, model_stage2_portable=portable,
                enable_refinement=True, compute_profile=profile,
            )
            result = {}
            errors = []
            worker.finished.connect(result.update)
            worker.error.connect(errors.append)
            worker.run()
            if errors or str(photo) not in result:
                raise RuntimeError(errors[0] if errors else "Нет результата обработки.")
            result_dir = output / photo.relative_to(source) if is_batch else output
            wings, points = _write_recognition_result(photo, result_dir, result[str(photo)])
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"Ошибка обработки «{photo.name}»: {exc}", file=sys.stderr, flush=True)
            continue
        report.append({"source": str(photo), "output": str(result_dir), "wings": wings, "points": points})

    if is_batch:
        payload = {
            "version": APP_VERSION,
            "processed": len(report),
            "failed": len(photos) - len(report),
            "wings": sum(item["wings"] for item in report),
            "points": sum(item["points"] for item in report),
            "files": report,
        }
    elif report:
        payload = {"wings": report[0]["wings"], "points": report[0]["points"], "version": APP_VERSION}
    else:
        return 1
    print(json.dumps(payload, ensure_ascii=False), flush=True)
    return int(len(report) != len(photos))


if __name__ == "__main__":
    sys.exit(main())
