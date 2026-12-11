"""Validated TPS import (read-only) and atomic TPSDig2/WingsDig-compatible export."""
from pathlib import Path
import math, os, shutil, tempfile
from .data_models import Wing, WingPoint
from .image_io import image_size


def inspect_tps_format(tps_path):
    """Определить формат существующего .tps без изменения файла (разделитель, ID=0, доп. строки)."""
    path = Path(tps_path)
    info = {
        "decimal_sep": ",",
        "has_id0": False,
        "id_line": None,
        "has_dot_coords": False,
        "has_comma_coords": False,
        "extra_footer": [],
    }
    if not path.exists():
        return info
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1251", errors="ignore")
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    i = 0
    extra = []
    while i < len(lines):
        up = lines[i].upper()
        if up.startswith("LM="):
            try:
                cnt = int(lines[i].split("=", 1)[1])
            except ValueError:
                i += 1
                continue
            i += 1
            for _ in range(max(0, cnt)):
                if i >= len(lines):
                    break
                for tok in lines[i].split():
                    if "." in tok:
                        info["has_dot_coords"] = True
                    elif "," in tok:
                        info["has_comma_coords"] = True
                i += 1
            while i < len(lines) and not lines[i].upper().startswith("LM="):
                ln = lines[i]
                lu = ln.upper()
                if lu.startswith("ID="):
                    if info["id_line"] is None:
                        info["id_line"] = ln
                    info["has_id0"] |= lu == "ID=0"
                elif not lu.startswith("IMAGE="):
                    extra.append(ln)
                i += 1
            continue
        i += 1
    if info["has_dot_coords"] and not info["has_comma_coords"]:
        info["decimal_sep"] = "."
    elif info["has_comma_coords"] and not info["has_dot_coords"]:
        info["decimal_sep"] = ","
    elif info["has_dot_coords"]:
        info["decimal_sep"] = "."
    info["extra_footer"] = extra
    return info


def load_tps_into_image(img_data, tps_path):
    path = Path(tps_path)
    if not path.exists(): return
    width, height = (img_data.width, img_data.height) if img_data.height else image_size(img_data.path)
    fmt = inspect_tps_format(path)
    raw = path.read_bytes()
    try: text = raw.decode('utf-8-sig')
    except UnicodeDecodeError: text = raw.decode('cp1251')
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    wings=[]; i=0
    found_block = False
    while i < len(lines):
        if not lines[i].upper().startswith('LM='):
            i+=1; continue
        found_block = True
        count=int(lines[i].split('=',1)[1]); i+=1
        if count < 0 or count % 8 or count > 100000: raise ValueError('TPS: LM должен быть неотрицательным кратным 8')
        points=[]
        for _ in range(count):
            if i >= len(lines): raise ValueError('TPS: недостаточно координат')
            fields=lines[i].replace(',','.').split(); i+=1
            if len(fields)!=2: raise ValueError('TPS: повреждённая строка координат')
            x,y=map(float,fields)
            if not math.isfinite(x) or not math.isfinite(y): raise ValueError('TPS: недопустимые координаты')
            points.append(WingPoint(x,height-y))
        while i<len(lines) and not lines[i].upper().startswith('LM='):
            i+=1
        wings.extend(
            Wing(
                points=[WingPoint(p.x, p.y) for p in points[j:j+8]],
                points_gt=[WingPoint(p.x, p.y) for p in points[j:j+8]],
                point_sources=['gt'] * 8,
            )
            for j in range(0, count, 8)
        )
    if not found_block:
        raise ValueError("TPS: отсутствует строка LM=")
    for idx, wing in enumerate(wings):
        wing.external_tps_row = idx
    img_data.width=width; img_data.height=height; img_data.wings=wings
    if hasattr(img_data, "tps_decimal_sep"):
        img_data.tps_decimal_sep = fmt["decimal_sep"]
    if hasattr(img_data, "tps_extra_footer"):
        img_data.tps_extra_footer = list(fmt["extra_footer"])
    if hasattr(img_data, "tps_id_line"):
        img_data.tps_id_line = fmt["id_line"]


def save_tps_from_image(
    img_data,
    tps_path,
    integer_pixels=True,
    decimal_sep=None,
    extra_footer=None,
    create_backup=False,
):
    path=Path(tps_path)
    existing_fmt = inspect_tps_format(path) if path.exists() else None
    if create_backup and path.exists():
        bak_path = path.with_name(path.name + ".bak")
        if not bak_path.exists():
            shutil.copy2(path, bak_path)

    if decimal_sep in (".", ","):
        eff_sep = decimal_sep
    elif existing_fmt is not None and existing_fmt.get("has_dot_coords") and not existing_fmt.get("has_comma_coords"):
        eff_sep = "."
    else:
        eff_sep = "." if getattr(img_data, "tps_decimal_sep", ",") == "." else ","

    eff_extra = list(extra_footer) if extra_footer is not None else list(getattr(img_data, "tps_extra_footer", []) or [])
    if not eff_extra and existing_fmt is not None and existing_fmt.get("extra_footer"):
        eff_extra = list(existing_fmt["extra_footer"])

    enabled_wings = [w for w in img_data.wings if w.is_enabled and not w.template_points_pending]
    lines=[f'LM={len(enabled_wings)*8}']
    for wing in enabled_wings:
        points=wing.get_active_points()
        if len(points)!=8: raise ValueError('TPS: требуется 8 точек на крыло')
        for x,y in points:
            if not math.isfinite(x) or not math.isfinite(y): raise ValueError('TPS: недопустимые координаты')
            y_tps=img_data.height-y
            if integer_pixels:
                x_out=float(int(round(x)))
                y_out=float(int(round(y_tps)))
            else:
                x_out=float(x)
                y_out=float(y_tps)
            coord_line = f'{x_out:.5f} {y_out:.5f}'
            if eff_sep == ",":
                coord_line = coord_line.replace('.', ',')
            lines.append(coord_line)
    lines.append(f'IMAGE={img_data.path.name}')
    id_line = existing_fmt.get("id_line") if existing_fmt is not None else None
    id_line = id_line or getattr(img_data, "tps_id_line", None)
    if id_line:
        lines.append(id_line)
    elif eff_sep == ",":
        lines.append("ID=0")
    for extra_ln in eff_extra:
        if extra_ln and extra_ln not in lines:
            lines.append(extra_ln)
    text='\r\n'.join(lines)+'\r\n'
    try: payload=text.encode('cp1251')
    except UnicodeEncodeError: payload=text.encode('utf-8')
    fd,temp=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as handle: handle.write(payload); handle.flush(); os.fsync(handle.fileno())
        os.replace(temp,path)
    finally:
        if os.path.exists(temp): os.unlink(temp)
