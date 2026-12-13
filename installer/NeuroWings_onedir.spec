# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller спецификация для НейроКрылья (ONEDIR)
Создает папку с EXE и всеми зависимостями
Более надёжно для PyTorch
"""

import sys
import os
from pathlib import Path
import importlib.util as _ilu

# Базовая директория проекта
base_dir = Path(os.path.abspath(SPECPATH)).parent

REQUIRED_MODEL_FILES = [
    'yolo_detect_best.pt',
    'yolo_pose_best.pt',
    'stage2_best.pth',
    'stage2_portable.pth',
    'subpixel_best.pth',
]


def resolve_models_dir():
    override = os.environ.get('NEUROWINGS_MODELS_DIR', '').strip()
    if override:
        candidate = Path(override).expanduser()
        if not candidate.is_absolute():
            candidate = (base_dir / candidate).resolve()
        if not candidate.exists():
            raise FileNotFoundError(f"Папка моделей не найдена: {candidate}")
        print(f"Using external models directory: {candidate}")
        return candidate
    return base_dir / 'models'


def validate_models_dir(models_path):
    allow_missing = os.environ.get('NEUROWINGS_ALLOW_MISSING_MODELS', '').strip().lower() in {'1', 'true', 'yes'}
    if allow_missing:
        return
    missing = [name for name in REQUIRED_MODEL_FILES if not (models_path / name).exists()]
    if missing:
        raise FileNotFoundError(
            "В папке моделей отсутствуют обязательные файлы: "
            + ", ".join(missing)
            + f". Проверенный путь: {models_path}"
        )


# Пути к важным папкам
models_dir = resolve_models_dir()
validate_models_dir(models_dir)
neurowings_dir = base_dir / 'neurowings'

sys.path.insert(0, SPECPATH)
from license_build import prepare_issuer
prepare_issuer(workpath)

# Определение скрытых импортов для PyTorch и других зависимостей
hiddenimports = [
    '_nw_license_issuer',
    'cryptography.hazmat.primitives.asymmetric.ed25519',
    'PyQt5.QtCore',
    'PyQt5.QtGui',
    'PyQt5.QtWidgets',
    'torch',
    'torchvision',
    'cv2',
    'numpy',
    'ultralytics',
    'openai',
    'psutil',
    'keyring',
    'keyring.backends.Windows',
    # Matplotlib (PNG + PDF-Паспорт)
    'matplotlib',
    'matplotlib.pyplot',
    'matplotlib.gridspec',
    'matplotlib.patches',
    'matplotlib.ticker',
    'matplotlib.font_manager',
    'matplotlib.ft2font',
    'matplotlib._type1font',
    'matplotlib._afm',
    'matplotlib.backends.backend_agg',
    'matplotlib.backends.backend_pdf',
    'matplotlib.backends._backend_pdf_ps',
    'matplotlib.backends.backend_mixed',
    # fontTools для TrueType сабсеттинга кириллицы (DejaVuSans)
    'fontTools',
    'fontTools.subset',
    'fontTools.ttLib',
    # Excel экспорт
    'openpyxl',
    'openpyxl.styles',
    'openpyxl.workbook',
    'openpyxl.worksheet',
    'openpyxl.cell._writer',
    'et_xmlfile',
    # SSL, PIL, GPT, CLI
    'certifi',
    'PIL.Image',
    'PIL.ImageDraw',
    'PIL.ImageFont',
    'PIL.ImageOps',
    'httpx',
    'httpcore',
    'anyio._backends._asyncio',
    'neurowings.batch_cli',
    'neurowings.core.aek_io',
    'neurowings.core.ai_interpreter',
    'neurowings.core.breed_standards',
    'neurowings.ui.breed_standards_dialog',
    # PyTorch зависимости
    'torch.nn',
    'torch.nn.functional',
    'torch.optim',
    'torch.utils.data',
    'torch._dynamo.polyfills',
    'torch._dynamo.polyfills.loader',
    'torch._dynamo.polyfills.fx',
    'torch._dynamo.polyfills.tensor',
    'torch._dynamo.polyfills.pytree',
    # OpenCV зависимости
    'cv2.data',
    'torchvision.models',
    'torchvision.transforms',
    # YOLO зависимости
    'ultralytics.models',
    'ultralytics.nn',
    'ultralytics.utils',
]
try:
    from PyInstaller.utils.hooks import collect_submodules as _collect_submodules
    hiddenimports.extend(_collect_submodules('fontTools.ttLib.tables'))
except Exception:
    pass
for _opt_mod in (
    'torchvision._C_stable',
    'torchvision.image_stable',
    'PIL._imagingft',
    'win32ctypes.core',
    'win32ctypes.core.ctypes',
    'neurowings.core._embedded_ai_defaults',
):
    if _opt_mod == 'neurowings.core._embedded_ai_defaults':
        if (neurowings_dir / 'core' / '_embedded_ai_defaults.py').is_file():
            hiddenimports.append(_opt_mod)
        continue
    try:
        if _ilu.find_spec(_opt_mod) is not None:
            hiddenimports.append(_opt_mod)
    except Exception:
        pass

# Данные приложения (модели, конфиги и т.д.)
datas = [
    (str(models_dir), 'models'),         # Папка с моделями
    (str(neurowings_dir), 'neurowings'), # Папка с кодом проекта
]

# Бинарные файлы - явно указываем torch DLLs чтобы PyInstaller
# гарантированно поместил их в torch/lib/ (а не в корень _internal)
binaries = []

_torch_spec = _ilu.find_spec('torch')
if _torch_spec and _torch_spec.submodule_search_locations:
    _torch_lib = Path(list(_torch_spec.submodule_search_locations)[0]) / 'lib'
    if _torch_lib.is_dir():
        for _dll in _torch_lib.glob('*.dll'):
            binaries.append((str(_dll), 'torch/lib'))

# Анализ основного скрипта
a = Analysis(
    [str(base_dir / 'run.py')],
    pathex=[workpath, str(base_dir)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={
        'matplotlib': {
            'backends': ['Agg', 'pdf'],
        },
    },
    runtime_hooks=[str(base_dir / 'installer' / 'runtime_hook_torch_dll.py')],
    excludes=[
        'scipy',
        'pandas',
        # Keep packaging aligned with the onefile build. NeuroWings does not
        # need AVIF support, and excluding these optional Pillow pieces avoids
        # broken onefile startup during archive extraction.
        'PIL.AvifImagePlugin',
        'PIL._avif',
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    noarchive=False,
)

# Удаление дубликатов
pyz = PYZ(a.pure)

# Создание папки с файлами (ONEDIR)
exe = EXE(
    pyz,
    a.scripts,
    [],  # Не включать binaries и datas в EXE
    exclude_binaries=True,  # ВАЖНО для onedir
    name='НейроКрылья',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,  # С консолью для отладки
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(neurowings_dir / 'assets' / 'app_icon.ico'),
)

# Создание папки COLLECT (все файлы)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='НейроКрылья',
)
