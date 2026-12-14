"""Проверка формы крыла и согласованное уточнение по исходным пикселям."""
from functools import lru_cache
import hashlib
from io import BytesIO
import logging
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from .landmark_refiner import _block

logger = logging.getLogger("NeuroWings")
ASSETS = Path(__file__).resolve().parents[1] / "assets"
DIGESTS = {
    "p1_aligned.npz": "b93396ffe52811b580d3f420b0e586fc5070935ab16503a5779e9db77122be84",
    "p1_native.npz": "da7d5a3123629f22ff8ced1d693275d28da79d55947da3609fefd4eeba7f9492",
    "p1_clear.npz": "fffd63bcbf3918c625c5f83b57dee8b186fea3e6d44edc40215f1bb17efaa2ef",
    "p1_firm.npz": "d0bf54c538aa7a9cc1d5bb177bb160f06920a5b55e15e61fb81d27c3e19729d2",
    "p1_plain.npz": "ce3f7ed6b615021c38ab8c10446c320473b401662217c9fb35881cdff292f5ca",
    "p1_wide.npz": "9af6303103e3dcbc044c54e77b903245b5e3ff669434bbb31a594eb4b68f9b9f",
    "micro14.npz": "1b81985982bd511cf32132f4fd731761ea2f3160b763deee3172ae3a6f24af8c",
    "shape.npz": "b604f5afcc8b488960988de81415b5c3edb97cab277455faab521560e484fdda",
    "scale12.npz": "2aa8541b3f2eef8a3f6135b896147d965f7f26b3b39686a912f784bd8c581331",
}


class Micro(nn.Module):
    """Восемь фрагментов без изменения масштаба, по одному на точку."""

    def __init__(self):
        super().__init__()
        self.a = _block(1, 16, 2)
        self.b = _block(16, 24, 2)
        self.c = nn.Sequential(_block(24, 40, 2), _block(40, 40))
        self.merge = _block(64, 24)
        self.head = nn.Sequential(_block(40, 16), nn.Conv2d(16, 8, 1))

    def forward(self, chips):
        x = chips.reshape(8, 1, 64, 64).float()
        x = (x - x.mean((-1, -2), keepdim=True)) / x.std((-1, -2), keepdim=True).clamp_min(6.)
        a = self.a(x.clamp(-4, 4))
        b = self.b(a)
        c = F.interpolate(self.c(b), scale_factor=2, mode="bilinear", align_corners=False)
        z = self.merge(torch.cat([b, c], 1))
        z = F.interpolate(z, scale_factor=2, mode="bilinear", align_corners=False)
        ids = torch.arange(8)
        maps = self.head(torch.cat([a, z], 1))[ids, ids].flatten(1).float()
        y, x = torch.meshgrid(torch.arange(32), torch.arange(32), indexing="ij")
        grid = torch.stack([x, y], -1).reshape(-1, 2).float()
        near_peak = (grid[None] - grid[maps.argmax(1), None, :]).abs().amax(2) <= 3
        probs = maps.masked_fill(~near_peak, -torch.inf).softmax(1)
        return (probs @ grid + .5) * 2 - .5 - 32


def _layer(inputs, outputs, kernel, stride=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel, stride, dilation, dilation=dilation, bias=False),
        nn.BatchNorm2d(outputs), nn.SiLU(),
    )


class Residual(nn.Module):
    def __init__(self, channels, dilation=1):
        super().__init__()
        self.body = nn.Sequential(
            _layer(channels, channels, 3, dilation=dilation),
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False), nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return F.silu(x + self.body(x))


class Axis(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.attend = nn.Conv2d(channels, 1, 1)
        self.head = nn.Sequential(
            nn.Conv1d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm1d(channels), nn.SiLU(), nn.Conv1d(channels, 8, 1),
        )

    def forward(self, x, dim):
        pooled = (self.attend(x).softmax(dim) * x).sum(dim)
        return self.head(pooled).transpose(1, 2).flatten(1)


class Scale(nn.Module):
    """Масштабирование по P1-P2 и отдельное уточнение двух координат."""

    def __init__(self):
        super().__init__()
        self.low = nn.Sequential(_layer(1, 24, 4, 2), Residual(24))
        self.down = _layer(24, 48, 4, 2)
        self.code = nn.Embedding(8, 96)
        self.context = nn.Sequential(Residual(48), Residual(48, 2), Residual(48))
        self.x, self.y = Axis(48), Axis(48)
        self.register_buffer("bins", torch.arange(128, dtype=torch.float32) * .5 - .25, persistent=False)

    def forward(self, chips):
        x = chips.reshape(8, 1, 64, 64).float()
        stdev, mean = torch.std_mean(x, dim=(-2, -1), correction=0, keepdim=True)
        x = ((x - mean) / stdev.clamp_min(5.)).clamp(-4., 4.)
        h = self.down(self.low(x.contiguous(memory_format=torch.channels_last)))
        # Каждой позиции в порядке WingsDig отвечает своя строка таблицы.
        scale, bias = self.code.weight.chunk(2, 1)
        h = self.context(h * (1. + scale[..., None, None]) + bias[..., None, None])
        logits = torch.stack((self.x(h, 2), self.y(h, 3)), dim=1).float()
        center = self.bins[logits.argmax(dim=-1, keepdim=True)]
        probs = logits.masked_fill((self.bins - center).abs() > 4., -torch.inf).softmax(-1)
        return (probs * self.bins).sum(-1) - 32.


def _arrays(name):
    raw = (ASSETS / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGESTS[name]:
        raise ValueError(f"не совпала контрольная сумма {name}")
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


@lru_cache(maxsize=1)
def _load():
    # Только числовые массивы из комплекта программы. Локальные сети работают
    # на процессоре и не меняют настройки потоков или устройства других моделей.
    try:
        shape = _arrays("shape.npz")
        micro, scale = Micro(), Scale()
        for net, name in ((micro, "micro14.npz"), (scale, "scale12.npz")):
            state = {k: torch.from_numpy(v) for k, v in _arrays(name).items()}
            net.load_state_dict(state, strict=True)
            net.eval()
        return shape, micro, scale
    except Exception as exc:
        logger.warning("Для уточнения точек применён способ версии 2.8.5. Причина: %s", exc)
        return None


def _valid(points, size):
    rounded = np.rint(points)
    return (rounded.shape == (8, 2) and np.isfinite(rounded).all()
            and (rounded >= 0).all() and (rounded < size).all()
            and len(np.unique(rounded, axis=0)) == 8)


def _shape_distances(pair, model):
    # Совмещаем форму с шаблоном, допуская зеркальное крыло.
    z = pair[..., 0] + 1j * pair[..., 1]
    z -= z.mean(axis=1, keepdims=True)
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    template = model["template"].conj()
    inner, reflected = z @ template, z.conj() @ template
    flip = np.abs(reflected) > np.abs(inner)
    z[flip] = z[flip].conj()
    inner[flip] = reflected[flip]
    z *= (inner.conj() / np.abs(inner))[:, None]
    features = np.column_stack((z.real, z.imag))
    d = features[:, None, :] - model["means"]
    return np.einsum("bki,kij,bkj->bk", d, model["precision"], d).min(axis=1)


def _choose_shape(current, direct, model):
    """Меняем весь набор только при явном выбросе и правдоподобной замене."""
    span = np.linalg.norm(direct[1] - direct[0])
    if span < 1:
        return current
    difference = np.linalg.norm(direct - current, axis=1) / span
    if difference.max() <= 16 / 640 or np.count_nonzero(difference <= .08) < 2:
        return current
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        old, new = _shape_distances(np.asarray((current, direct), dtype=float), model)
    plausible, outlier = model["cutoffs"]
    if (np.isfinite(old) and np.isfinite(new) and old > outlier
            and new < plausible and old > max(new + 10., 1.5 * new)):
        return direct
    return current


def _offsets(crop, points, span, micro, scale_net):
    gray = np.asarray(Image.fromarray(crop[:, :, ::-1]).convert("L"))
    centers = np.rint(points).astype(int)
    u = np.arange(128) - 64
    py = (centers[:, 1, None, None] + u[None, :, None]).clip(0, gray.shape[0] - 1)
    px = (centers[:, 0, None, None] + u[None, None, :]).clip(0, gray.shape[1] - 1)
    chips = torch.from_numpy(gray[py, px])
    scale = torch.tensor(span / 640., dtype=torch.float32)
    axis = torch.arange(64, dtype=torch.float32) - 32
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    grid = (torch.stack([xx, yy], -1) * scale + .5) / 64
    normalized = F.grid_sample(chips[:, None].float(), grid.expand(8, -1, -1, -1),
                               align_corners=False, padding_mode="border")
    return micro(chips[:, 32:96, 32:96]).numpy(), (scale_net(normalized) * scale).numpy()


def _combine(points, span, native, scaled):
    target = np.rint(points) + (native + scaled) * .5
    agree = np.linalg.norm(native - scaled, axis=-1) * 640 / span < 3.
    small = np.linalg.norm(target - points, axis=-1) * 640 / span <= 5.
    enabled = agree & small
    enabled[0] = False  # Для первой точки используются отдельные сети.
    return np.where(enabled[:, None], points * .25 + target * .75, points)


@torch.inference_mode()
def refine(crop, previous, chosen, direct):
    size = crop.shape[1::-1]
    if not (_valid(previous, size) and _valid(chosen, size)):
        return chosen
    models = _load()
    if models is None:
        return chosen
    shape, micro, scale = models
    # При совпавших точках общего прогноза проверяем только прежнюю
    # расстановку. В локальные сети передаём восемь разных центров.
    points = _choose_shape(chosen, direct, shape) if _valid(direct, size) else chosen
    span = float(np.linalg.norm(points[1] - points[0]))
    if 400 <= span <= 990:
        native, scaled = _offsets(crop, points, span, micro, scale)
        result = _combine(points, span, native, scaled)
        if _valid(result, size):
            points = result
    try:
        from .first_point import prefer_direct
        return prefer_direct(points, direct, size, shape)
    except Exception:
        logger.warning("Сохранена первая точка версии 2.8.6", exc_info=True)
        return points
