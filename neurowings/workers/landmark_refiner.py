"""Уточнение восьми точек на исходном фрагменте крыла в порядке WingsDig."""
from functools import lru_cache
import hashlib
from io import BytesIO
import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..core.models import TORCH_AVAILABLE

if TORCH_AVAILABLE:
    import torch
    from torch import nn
    from torch.nn import functional as F

logger = logging.getLogger("NeuroWings")
WEIGHTS = Path(__file__).resolve().parents[1] / "assets" / "landmarks_24.npz"
SHA256 = "1f64b1cd76af81a894b1b800c68b459738fc267219613702aeffe058dfe9af6f"
WIDTH, HEIGHT, STRIDE = 384, 288, 2
MIN_TILT_DEGREES = 10.


def _block(inputs, outputs, stride=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False),
        nn.GroupNorm(4, outputs), nn.SiLU(),
        nn.Conv2d(outputs, outputs, 3, 1, 1, bias=False),
        nn.GroupNorm(4, outputs), nn.SiLU(),
    )


class LandmarkNet(nn.Module if TORCH_AVAILABLE else object):
    def __init__(self):
        super().__init__()
        self.a = _block(4, 12, 2)
        self.b = _block(12, 20, 2)
        self.c = _block(20, 32, 2)
        self.d = nn.Sequential(_block(32, 48, 2), _block(48, 64, 2), _block(64, 64))
        self.merge3 = _block(96, 32)
        self.merge2 = _block(52, 24)
        self.merge1 = _block(36, 16)
        self.head = nn.Conv2d(16, 8, 1)

    @staticmethod
    def combine(up, skip):
        up = F.interpolate(up, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat((up, skip), 1)

    def forward(self, x):
        a = self.a(x)
        b = self.b(a)
        c = self.c(b)
        merged = self.merge3(self.combine(self.d(c), c))
        merged = self.merge2(self.combine(merged, b))
        return self.head(self.merge1(self.combine(merged, a)))


@lru_cache(maxsize=2)
def _load(device):
    # Загружаем только сверенные числовые массивы. Старая схема остаётся
    # доступной и в сборке без этих весов.
    try:
        raw = WEIGHTS.read_bytes()
        if hashlib.sha256(raw).hexdigest() != SHA256:
            raise ValueError("не совпала контрольная сумма")
        with np.load(BytesIO(raw), allow_pickle=False) as archive:
            state = {name: torch.from_numpy(archive[name]) for name in archive.files}
        model = LandmarkNet()
        model.load_state_dict(state, strict=True)
        return model.eval().to(device)
    except Exception as exc:
        logger.warning("Применён прежний алгоритм расстановки точек. Причина: %s", exc)
        return None


def _prepare(crop):
    h, w = crop.shape[:2]
    ratio = min(WIDTH / w, HEIGHT / h)
    cw, ch = round(w * ratio), round(h * ratio)
    left, top = (WIDTH - cw) // 2, (HEIGHT - ch) // 2
    gray = Image.fromarray(crop[:, :, ::-1]).convert("L")
    pixels = torch.from_numpy(np.array(gray.resize((cw, ch), Image.Resampling.LANCZOS),
                                       dtype=np.float32)) / 255
    x = torch.zeros((4, HEIGHT, WIDTH))
    x[0, top:top + ch, left:left + cw] = (
        (pixels - pixels.mean()) / pixels.std().clamp(min=.08)
    ).clamp(-4, 4)
    x[1, top:top + ch, left:left + cw] = 1
    x[2] = torch.linspace(-1, 1, WIDTH).view(1, -1)
    x[3] = torch.linspace(-1, 1, HEIGHT).view(-1, 1)
    return x, np.array([cw / w, ch / h]), np.array([left, top])


def _decode(scores, scale, offset, size):
    """Ищем пики только на снимке. Центры пикселей переводим обратно без обрезки."""
    if scores.shape != (8, HEIGHT // STRIDE, WIDTH // STRIDE) or not np.isfinite(scores).all():
        return None
    axes = [((np.arange(n // STRIDE) + .5) * STRIDE - o) / k - .5
            for n, o, k in zip((WIDTH, HEIGHT), offset, scale)]
    (xs, ys), (w, h) = axes, size
    valid = ((xs >= 0) & (xs < w))[None, :] & ((ys >= 0) & (ys < h))[:, None]
    if not valid.any() or (np.ptp(scores[:, valid], axis=1) <= 1e-6).any():
        return None
    masked = np.where(valid, scores, -np.inf)
    result = []
    for plane in masked:
        y, x = np.unravel_index(plane.argmax(), plane.shape)
        sy, sx = slice(max(0, y - 3), y + 4), slice(max(0, x - 3), x + 4)
        weights = np.exp(plane[sy, sx] - plane[y, x])
        weights /= weights.sum()
        result.append([weights.sum(0) @ xs[sx], weights.sum(1) @ ys[sy]])
    return np.asarray(result)


def predict(crop, device="cpu"):
    """Принимает исходный BGR без нормализации каскада. Выдаёт местные координаты."""
    if not TORCH_AVAILABLE or crop is None or crop.ndim != 3 or crop.shape[2] != 3:
        return None
    h, w = crop.shape[:2]
    if min(h, w) < 16 or max(h, w) > 5 * min(h, w) or crop.dtype != np.uint8:
        return None
    with torch.inference_mode():
        model = _load(str(device))
        if model is None:
            return None
        x, scale, offset = _prepare(crop)
        logits = model(x.unsqueeze(0).to(device))[0].float().cpu().numpy()
        return _decode(logits, scale, offset, (w, h))


def choose(previous, candidate, size):
    """Обе оценки в локальных координатах. Не переносим ошибку на соседнее крыло."""
    if candidate is None:
        return previous
    old, new = np.asarray(previous, dtype=float), np.asarray(candidate, dtype=float)
    if old.shape != (8, 2) or new.shape != (8, 2) or not np.isfinite([old, new]).all():
        return previous
    span = np.linalg.norm(old[1] - old[0])
    if span < 1 or (new < 0).any() or (new >= size).any():
        return previous
    pairs = np.linalg.norm(new[:, None] - new[None, :], axis=-1)
    if (pairs[np.triu_indices(8, 1)] < 1).any():
        return previous
    # Допуск 2,5% длины P1-P2, независимо от разрешения скана.
    far = np.linalg.norm(new - old, axis=1) > span * (16 / 640)
    if far.sum() > 2:
        return previous
    combined = np.where(far[:, None], old, new)
    # Короткий отрезок P6-P7 чувствителен к сдвигу даже на один пиксель.
    # Согласуем всю тройку кубитального индекса, округляем только на выходе.
    combined[4:7] = (old[4:7] + combined[4:7]) * 0.5
    rounded = np.rint(combined)
    if ((rounded < 0).any() or (rounded >= size).any()
            or len(np.unique(rounded, axis=0)) != 8):
        return previous
    return combined


def _align_crop(crop, points):
    """Выровнять ось P1-P2, сохранив направление и зеркальность крыла."""
    if points.shape != (8, 2) or not np.isfinite(points).all():
        return crop, points, None
    dx, dy = points[1] - points[0]
    angle = (np.degrees(np.arctan2(dy, dx)) + 90.) % 180. - 90.
    span = np.hypot(dx, dy)
    if abs(angle) < MIN_TILT_DEGREES or span < 30:
        return crop, points, None
    if (points < 0).any() or (points >= crop.shape[1::-1]).any():
        return crop, points, None

    # Поля отсчитываем от восьми точек, чтобы при большом наклоне в окно
    # сети не попадали лишний фон и части соседнего крыла.
    matrix = cv2.getRotationMatrix2D(tuple(points.mean(0)), float(angle), 1.)
    rotated = points @ matrix[:, :2].T + matrix[:, 2]
    margin = .15 * span
    start = np.floor(rotated.min(0) - margin)
    size = np.ceil(rotated.max(0) + margin) - start
    matrix[:, 2] -= start
    aligned = cv2.warpAffine(crop, matrix, tuple(size.astype(int)),
                             flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return aligned, rotated - start, cv2.invertAffineTransform(matrix)


def refine_crop(crop, previous, origin, device, *, local_refinement=True):
    if crop is None:
        return previous
    try:
        original = np.asarray(previous, dtype=float) - origin
        size = crop.shape[1::-1]
        crop, local, inverse = _align_crop(crop, original)
        candidate = predict(crop, device)
        if candidate is None:
            return previous
        chosen = choose(local, candidate, crop.shape[1::-1])
        if local_refinement and TORCH_AVAILABLE:
            try:
                from . import local_refiner
                chosen = local_refiner.refine(crop, local, chosen, candidate)
            except Exception:
                logger.warning("Сохранена расстановка точек версии 2.8.5", exc_info=True)
        if inverse is not None:
            # После интерполяции у локальных сетей появляется погрешность.
            # Согласуем близкие оценки с каскадом на исходных пикселях.
            span = np.linalg.norm(local[1] - local[0])
            shift = np.linalg.norm(chosen - local, axis=1)
            if (shift > .08 * span).any():
                return previous
            if local_refinement and (shift <= span * (16 / 640)).all():
                chosen = (chosen + local) * .5
            chosen = chosen @ inverse[:, :2].T + inverse[:, 2]
            rounded = np.rint(chosen)
            if (not np.isfinite(chosen).all() or (chosen < 0).any() or (rounded >= size).any()
                    or len(np.unique(rounded, axis=0)) != 8):
                return previous
        return [tuple(p) for p in (chosen + origin).tolist()]
    except Exception:
        logger.warning("Пропущено дополнительное уточнение точек", exc_info=True)
        return previous
