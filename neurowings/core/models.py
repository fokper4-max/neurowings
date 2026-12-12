#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NeuroWings - Нейросетевые модели
Обновлено для models_trained_2025_01_19
"""

import logging
import hashlib, json
from pathlib import Path
import re
from typing import Any, Dict, Tuple

logger = logging.getLogger("NeuroWings")

TORCH_IMPORT_ERROR = None
TORCHVISION_MODELS_AVAILABLE = False
TORCHVISION_MODELS_IMPORT_ERROR = None

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except (ImportError, OSError, RuntimeError) as e:
    TORCH_AVAILABLE = False
    TORCH_IMPORT_ERROR = str(e)
    logger.warning(f"PyTorch не установлен: {e}. Нейросетевые функции недоступны.")

if TORCH_AVAILABLE:
    try:
        from torchvision import models as torchvision_models
        TORCHVISION_MODELS_AVAILABLE = True
    except (ImportError, OSError, RuntimeError) as e:
        TORCHVISION_MODELS_IMPORT_ERROR = str(e)
        logger.warning(
            f"torchvision.models недоступен: {e}. "
            "Stage2/SubPixel-модели будут отключены, базовая обработка останется доступной."
        )


class Stage2Model(nn.Module if TORCH_AVAILABLE else object):
    """
    Модель Stage2 для уточнения координат точек (новая архитектура 2025).
    ResNet34 backbone + регрессионная голова.
    Выход: прямое смещение в пикселях от центра патча.
    """

    def __init__(self):
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch required for Stage2Model")
        if not TORCHVISION_MODELS_AVAILABLE:
            raise ImportError("torchvision.models required for Stage2Model")

        super().__init__()
        resnet = torchvision_models.resnet34(weights=None)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        self.fc = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2)
        )

    def forward(self, x):
        x = self.backbone(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class SubPixelModel(nn.Module if TORCH_AVAILABLE else object):
    """
    Модель SubPixel для субпиксельного уточнения координат (новая 2025).
    Custom CNN для патчей 64x64.
    Выход: прямое смещение в пикселях от центра патча.
    """

    def __init__(self):
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch required for SubPixelModel")

        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.regressor = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(256, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = x.view(x.size(0), -1)
        return self.regressor(x)


def verify_model(path):
    manifest = json.loads((Path(__file__).parent / "model_manifest.json").read_text(encoding="utf-8"))
    p=Path(path)
    if hashlib.sha256(p.read_bytes()).hexdigest() != manifest.get(p.name):
        raise ValueError('Checkpoint is not in the verified release manifest')


def load_trusted_checkpoint(path, device):
    verify_model(path)
    return torch.load(path, map_location=device, weights_only=False)


def load_stage2_model(model_path: str, device):
    """
    Загрузить модель Stage2 из файла.

    Args:
        model_path: Путь к .pth файлу
        device: torch.device

    Returns:
        Stage2Model или None при ошибке
    """
    if not TORCH_AVAILABLE:
        return None
    if not TORCHVISION_MODELS_AVAILABLE:
        logger.warning(
            "Stage2 модель отключена: torchvision.models недоступен (%s)",
            TORCHVISION_MODELS_IMPORT_ERROR or "unknown error",
        )
        return None

    try:
        model = Stage2Model()
        state = load_trusted_checkpoint(model_path, device)

        if isinstance(state, dict) and 'model_state_dict' in state:
            model.load_state_dict(state['model_state_dict'])
        else:
            model.load_state_dict(state)

        model.to(device)
        model.eval()
        logger.info(f"Stage2 модель успешно загружена из {model_path}")
        return model
    except FileNotFoundError:
        logger.error(f"Файл модели не найден: {model_path}")
        return None
    except Exception as e:
        logger.error(f"Ошибка загрузки Stage2 модели: {e}", exc_info=True)
        return None


def load_subpixel_model(model_path: str, device):
    """
    Загрузить модель SubPixel из файла.

    Args:
        model_path: Путь к .pth файлу
        device: torch.device

    Returns:
        SubPixelModel или None при ошибке
    """
    if not TORCH_AVAILABLE:
        return None

    try:
        model = SubPixelModel()
        state = load_trusted_checkpoint(model_path, device)

        if isinstance(state, dict) and 'model_state_dict' in state:
            model.load_state_dict(state['model_state_dict'])
        else:
            model.load_state_dict(state)

        model.to(device)
        model.eval()
        logger.info(f"SubPixel модель успешно загружена из {model_path}")
        return model
    except FileNotFoundError:
        logger.error(f"Файл модели SubPixel не найден: {model_path}")
        return None
    except Exception as e:
        logger.error(f"Ошибка загрузки SubPixel модели: {e}", exc_info=True)
        return None


def get_device():
    """Получить доступное устройство (CUDA/MPS/CPU)"""
    if not TORCH_AVAILABLE:
        return None

    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"Используется GPU: {torch.cuda.get_device_name(0)}")
        return device
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        logger.info("Используется Apple MPS")
        return torch.device("mps")
    else:
        logger.info("Используется CPU")
        return torch.device("cpu")


# -----------------------------------------------------------------------------
# ПОРТАБЕЛЬНАЯ Stage2 (нормализованный выход, итеративное уточнение)
# -----------------------------------------------------------------------------
class Stage2PortableModel(nn.Module if TORCH_AVAILABLE else object):
    """
    Stage2 из версии 1.6: выход - нормализованное смещение, умножается на STAGE2_CROP_HALF.
    """
    def __init__(self):
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch required for Stage2PortableModel")
        if not TORCHVISION_MODELS_AVAILABLE:
            raise ImportError("torchvision.models required for Stage2PortableModel")
        super().__init__()
        resnet = torchvision_models.resnet34(weights=None)
        self.bb = nn.Sequential(*list(resnet.children())[:-1])
        self.hd = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 64), nn.ReLU(),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.hd(self.bb(x))


def load_stage2_portable_model(model_path: str, device):
    """Загрузить портативную Stage2 модель."""
    if not TORCH_AVAILABLE:
        return None
    if not TORCHVISION_MODELS_AVAILABLE:
        logger.warning(
            "Stage2 portable отключена: torchvision.models недоступен (%s)",
            TORCHVISION_MODELS_IMPORT_ERROR or "unknown error",
        )
        return None
    try:
        model = Stage2PortableModel()
        state = load_trusted_checkpoint(model_path, device)
        if isinstance(state, dict) and 'model_state_dict' in state:
            model.load_state_dict(state['model_state_dict'])
        else:
            model.load_state_dict(state)
        model.to(device)
        model.eval()
        logger.info(f"Stage2 portable модель успешно загружена из {model_path}")
        return model
    except FileNotFoundError:
        logger.error(f"Файл модели не найден: {model_path}")
        return None
    except Exception as e:
        logger.error(f"Ошибка загрузки Stage2 portable: {e}", exc_info=True)
        return None


# Имена стабильны, метаданные и хеши выпуска хранятся только в манифесте.
OPTIONAL_V3_MODEL_SPECS = (
    "yolo_pose_19pt.pt",
    "hindwing_hamuli_det.pt",
    "wing_caste_quality.pt",
)


def get_optional_model_manifest() -> Dict[str, Dict[str, Any]]:
    """Прочитать описания будущих моделей без изменения базового манифеста."""
    try:
        manifest = json.loads((Path(__file__).parent / "model_manifest.json").read_text(encoding="utf-8"))
        specs = manifest.get("optional_v3", {})
        if not isinstance(specs, dict):
            return {}
        return {name: dict(specs[name]) for name in OPTIONAL_V3_MODEL_SPECS
                if isinstance(specs.get(name), dict)}
    except (OSError, ValueError, AttributeError):
        logger.warning("Не удалось прочитать манифест дополнительных моделей.")
        return {}


def verify_optional_model(path, spec_name=None) -> Tuple[bool, str]:
    """Не загружать веса без заранее опубликованного SHA-256."""
    try:
        path = Path(path)
        name = path.name if spec_name is None else spec_name
        spec = get_optional_model_manifest().get(name)
        if spec is None:
            return False, "Модель не найдена в дополнительном манифесте"
        if not path.is_file():
            return False, "Файл модели не найден"
        expected = spec.get("sha256", "")
        if expected == "":
            return False, "Веса модели ещё не выпущены в релизном манифесте"
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
            return False, "Неверный SHA-256 в манифесте модели"
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected.lower():
            return False, "SHA-256 модели не совпадает с манифестом"
        return True, "Модель проверена"
    except (OSError, TypeError, ValueError):
        return False, "Не удалось проверить файл модели"


def get_optional_model_status(models_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Наличие файла не означает готовность модели к работе."""
    specs = get_optional_model_manifest()
    result = {}
    for name in OPTIONAL_V3_MODEL_SPECS:
        path = Path(models_dir) / name
        verified, message = verify_optional_model(path, name)
        result[name] = {"installed": path.is_file(), "verified": verified,
                        "status": message, "path": str(path),
                        "description": specs.get(name, {}).get("description", "")}
    return result


def _load_optional_stub(models_dir, name, device=None):
    """Точка расширения: загрузчик появится вместе с проверенными весами.

    Даже файл с корректным хешем пока не исполняется. Архитектуру и формат
    результата следует зафиксировать при выпуске конкретной модели.
    """
    verified, message = verify_optional_model(Path(models_dir) / name, name)
    if not verified:
        logger.info("Дополнительная модель %s отключена: %s", name, message)
        return None
    logger.warning("Модель %s проверена, но загрузчик ещё не выпущен.", name)
    return None


def load_pose19_model(models_dir, device=None):
    """Будущий детектор 19 точек переднего крыла."""
    return _load_optional_stub(models_dir, "yolo_pose_19pt.pt", device)


def load_hamuli_model(models_dir, device=None):
    """Будущий подсчёт зацепок и поиск добавочной жилки."""
    return _load_optional_stub(models_dir, "hindwing_hamuli_det.pt", device)


def load_caste_quality_model(models_dir, device=None):
    """Будущий классификатор касты, стороны и повреждений."""
    return _load_optional_stub(models_dir, "wing_caste_quality.pt", device)
