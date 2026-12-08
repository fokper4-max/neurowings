"""Offline batch recognition, reproducible overlay export, and smoke-export diagnostics."""
import argparse, hashlib, inspect, json, os, sys, traceback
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

def main(args):
    parser=argparse.ArgumentParser()
    parser.add_argument('--recognize',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--power-mode',default='auto',choices=['auto','ultra_quality','turbo_speed','eco'])
    opts=parser.parse_args(args)
    import torch
    from ultralytics import YOLO
    from PyQt5.QtWidgets import QApplication
    from .core.constants import APP_VERSION
    from .core.hardware_profiler import HardwareProfiler
    from .core.image_io import read_rgb
    from .core.data_models import ImageData
    from .core.tps_io import save_tps_from_image
    from .workers.processing import ProcessingWorker
    from PIL import Image
    out=Path(opts.output);out.mkdir(parents=True,exist_ok=True)
    photo=Path(opts.recognize)
    root=Path(getattr(sys,'_MEIPASS',Path(__file__).resolve().parent.parent))
    models=Path(os.environ.get('NEUROWINGS_MODELS_DIR', str(root/'models')))
    manifest=json.loads((Path(__file__).parent/'core/model_manifest.json').read_text())
    for name in ['yolo_detect_best.pt','yolo_pose_best.pt']:
        if hashlib.sha256((models/name).read_bytes()).hexdigest()!=manifest[name]:
            raise ValueError('Model checksum mismatch: '+name)
    from .core.models import load_stage2_model, load_subpixel_model, load_stage2_portable_model
    profile=HardwareProfiler.apply_profile(opts.power_mode)
    device=torch.device(profile.device if profile.device in ('cuda','mps') else 'cpu')
    m_s2 = load_stage2_model(models/'stage2_best.pth', device) if (models/'stage2_best.pth').exists() else None
    m_sp = load_subpixel_model(models/'subpixel_best.pth', device) if (models/'subpixel_best.pth').exists() else None
    m_port = load_stage2_portable_model(models/'stage2_portable.pth', device) if (models/'stage2_portable.pth').exists() else None
    worker=ProcessingWorker(
        [photo],
        YOLO(str(models/'yolo_detect_best.pt')),
        YOLO(str(models/'yolo_pose_best.pt')),
        m_s2,
        device,
        model_subpixel=m_sp,
        model_stage2_portable=m_port,
        enable_refinement=True,
        compute_profile=profile,
    )
    result={};errors=[]
    worker.finished.connect(result.update);worker.error.connect(errors.append)
    worker.run()
    if errors: raise RuntimeError(errors)
    wings=result[str(photo)]
    wings.sort(key=lambda w:(round(w.get_center()[1]/400),w.get_center()[0]))
    rgb=read_rgb(photo)
    dest=out/(photo.stem+'-normalized.jpg');Image.fromarray(rgb).save(dest,quality=98)
    data=ImageData(dest,wings=wings,width=rgb.shape[1],height=rgb.shape[0])
    save_tps_from_image(data,dest.with_suffix('.tps'))
    rows=[w.get_active_points() for w in wings]
    (out/'points.json').write_text(json.dumps(rows, default=float))
    from PIL import ImageDraw, ImageFont
    overlay=Image.fromarray(rgb)
    draw=ImageDraw.Draw(overlay)
    try:
        point_font=ImageFont.load_default(size=22)
        wing_font=ImageFont.load_default(size=46)
    except TypeError:
        point_font=wing_font=ImageFont.load_default()
    for i,points in enumerate(rows):
        for j,(x,y) in enumerate(points):
            draw.ellipse((x-1,y-1,x+1,y+1),fill='red')
            draw.text((x+4,y-16),str(j+1),fill='blue',font=point_font)
        cx=sum(p[0] for p in points)/8;cy=sum(p[1] for p in points)/8
        draw.text((cx,cy-120),'['+str(i+1)+']',fill='blue',font=wing_font,stroke_width=1,stroke_fill='white')
    overlay.save(out/(photo.stem+'-points.jpg'),quality=95)
    print(json.dumps({'wings':len(wings),'points':sum(map(len,rows)),'version':APP_VERSION}),flush=True)
    return 0
