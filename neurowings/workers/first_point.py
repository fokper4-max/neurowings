"""Уточнение P1 на исходных пикселях только для новых автоматических разметок."""
from dataclasses import replace
from functools import lru_cache
import logging

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from ..core.data_models import WingPoint
from . import local_refiner as local

logger = logging.getLogger("NeuroWings")


class _Residual(nn.Module):
    def __init__(self, channels, dilation=1):
        super().__init__()
        self.main = nn.Sequential(
            local._layer(channels, channels, 3, dilation=dilation),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return F.silu(x + self.main(x))


class _Specialist(nn.Module):
    def __init__(self):
        super().__init__()
        layer = local._layer
        self.local = nn.Sequential(layer(1, 16, 3), layer(16, 24, 3, 2), _Residual(24))
        self.deep = nn.Sequential(
            layer(24, 48, 3, 2), _Residual(48), _Residual(48, 2), _Residual(48), layer(48, 32, 3),
        )
        self.head = nn.Sequential(
            layer(56, 24, 3), _Residual(24), nn.Conv2d(24, 4, 1), nn.PixelShuffle(2),
        )

    def forward(self, x):
        x = x - x.mean((-1, -2), keepdim=True)
        x = (x / x.square().mean((-1, -2), keepdim=True).clamp(min=16).sqrt()).clamp(-4, 4)
        h = self.local(x.contiguous(memory_format=torch.channels_last))
        y = F.interpolate(self.deep(h), scale_factor=2, mode="bilinear", align_corners=False)
        return self.head(torch.cat((h, y), 1)).flatten(1).float()


@lru_cache(maxsize=3)
def _load(small=False, scan=False):
    names = ("p1_aligned.npz", "p1_native.npz")
    if small:
        names = ("p1_clear.npz", "p1_firm.npz")
    elif scan:
        names = ("p1_plain.npz", "p1_wide.npz")
    try:
        nets = []
        for name in names:
            arrays = local._arrays(name)
            net = _Specialist()
            net.load_state_dict({k: torch.from_numpy(v) for k, v in arrays.items()}, strict=True)
            nets.append(net.eval())
        return tuple(nets)
    except Exception as exc:
        logger.warning("Пропущено уточнение первой точки по моделям %s. Причина: %s", names, exc)
        return None


def prefer_direct(points, direct, size, shape):
    """Проверяем P1 общего прогноза по форме и пяти опорным точкам из семи."""
    if not local._valid(direct, size) or np.array_equal(points[0], direct[0]):
        return points
    proposed = points.copy()
    proposed[0] = direct[0]
    if not local._valid(proposed, size):
        return points
    span = np.linalg.norm(direct[1] - direct[0])
    if np.count_nonzero(_norm(direct[1:] - points[1:]) <= .08 * span) < 5:
        return points
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        scores = local._shape_distances(np.array((proposed, direct), dtype=float), shape)
    if np.isfinite(scores).all() and max(scores) < shape["cutoffs"][0] and _load() is not None:
        return proposed
    return points


def _norm(a):
    return np.linalg.norm(a, axis=-1)


def _axes(points):
    # Длину P1-P2 приводим к 640. Поперечная ось всегда направлена к P8.
    axis = (points[:, 1] - points[:, 0]) / 640
    cross = np.stack((-axis[:, 1], axis[:, 0]), axis=1)
    cross[((points[:, 7] - points[:, 0]) * cross).sum(1) < 0] *= -1
    return np.stack((axis, cross), axis=1)


def _contour(gray, axes):
    """Дальний от P2 край связной светлой области радиальной ячейки."""
    dy, dx = np.mgrid[-34:35, -35:48]
    coords = 96 + axes[0] * dx[..., None] + axes[1] * dy[..., None]
    tile = cv2.remap(gray, coords.astype("float32"), None, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE).astype("float32")
    tile = cv2.GaussianBlur(tile, (7, 7), 1.25)
    lo = np.percentile(tile[19:50, 10:38], 8)
    hi = np.percentile(tile[22:47, 54:77], 75)
    if hi - lo < 22:
        return None
    z = (tile - lo) / (hi - lo)
    _, labels = cv2.connectedComponents((z >= .5).astype("uint8"))
    ids = labels[29:40, 59:74].ravel()
    region = np.bincount(ids).argmax()
    if region == 0 or np.mean(ids == region) < .55:
        return None
    edge = np.argmax(labels == region, axis=1)
    y = np.flatnonzero((edge > 1) & (edge < 62))
    if len(y) < 10:
        return None
    x = edge[y]
    xx = x - 35 - (z[y, x] - .5) / np.maximum(z[y, x] - z[y, x - 1], 1e-6)
    yy = y - 34
    dist = np.hypot(640 - xx, yy)
    near = dist >= dist.max() - .45
    if np.ptp(yy[near]) > 22 or np.max(np.abs(yy[near])) > 29:
        return None
    return np.mean(xx[near]), np.mean(yy[near])


def _samples(rgb, points, axes):
    # Не копируем весь скан в память. Радиус 96 покрывает контур при размахе
    # до 990, даже если крыло повёрнуто. Для одиночных крыльев достаточно 48.
    chips = np.empty((len(points), 96, 96), np.uint8)
    offsets = np.full((len(points), 2), np.nan)
    for i, (x, y) in enumerate(points[:, 0].astype(int)):
        contour = len(points) >= 8 and 400 <= _norm(axes[i, 0]) * 640 <= 990
        radius = 96 if contour else 48
        u = np.arange(-radius, radius)
        tile = rgb[(y + u[:, None]).clip(0, len(rgb) - 1), (x + u).clip(0, rgb.shape[1] - 1)]
        gray = np.asarray(Image.fromarray(tile).convert("L"))
        if contour:
            offset = _contour(gray, axes[i])
            if offset is not None:
                offsets[i] = offset
            gray = gray[48:144, 48:144]
        chips[i] = gray
    return chips, offsets


@torch.inference_mode()
def _predict(chips, axes, nets):
    """Каждая сеть видит пять окон, сдвинутых относительно исходной P1."""
    u = torch.arange(48, dtype=torch.float32) - 23.5
    y, x = torch.meshgrid(u, u, indexing="ij")
    grid = torch.stack((x, y), -1).reshape(1, -1, 2)
    shifts = torch.tensor([[0., 0.], [3., 0.], [-3., 0.], [0., 3.], [0., -3.]])
    results = []
    for start in range(0, len(chips), 32):
        basis = torch.tensor(axes[start:start + 32], dtype=torch.float32)
        length = basis[:, 0].norm(dim=1, keepdim=True).unsqueeze(-1).clamp(min=1e-4)
        unit = basis / length
        max_scale = 1.25 / unit.abs().sum(1, keepdim=True).amax(2, keepdim=True)
        image = torch.from_numpy(chips[start:start + 32]).float().unsqueeze(1)
        image = image.repeat_interleave(len(shifts), dim=0)
        shift = shifts.repeat(len(basis), 1)
        votes = []
        for net, scale in zip(nets, (length.clamp(.68, 1.2), torch.ones_like(length))):
            matrix = (unit * torch.minimum(scale, max_scale)).repeat_interleave(len(shifts), dim=0)
            coords = ((grid - shift[:, None]) @ matrix).view(-1, 48, 48, 2)
            patches = F.grid_sample(image, (coords + .5) / 48, padding_mode="border", align_corners=False)
            scores = net(patches)
            peak = grid[0, scores.argmax(-1)]
            dist = (grid - peak[:, None]).square().sum(-1)
            weight = scores.masked_fill(dist > 6 ** 2, -torch.inf).softmax(-1)
            prediction = (weight[:, :, None] * grid).sum(1) - shift
            votes.append((prediction[:, None] @ matrix).reshape(len(basis), len(shifts), 2).numpy())
        results.append(np.stack(votes, axis=1))
    return np.concatenate(results)


def _resolve(points, axes, offsets, votes, size):
    """Согласование внутри одного скана. Возвращаем только координаты P1."""
    axis, cross = axes[:, 0], axes[:, 1]
    span = _norm(axis) * 640
    scale = 640 / np.maximum(span, 1.)
    eligible = (span >= 400) & (span <= 990)
    result = points[:, 0].copy()
    plausible = (_norm(offsets) < 16) & (np.abs(offsets[:, 0]) <= 8) & eligible
    count = plausible.sum()
    allow_nets = True
    if count >= 8 and count >= .5 * len(points):
        y = offsets[plausible, 1]
        median = np.median(y)
        if count >= 10 and count >= .6 * len(points) and abs(median) >= 4 and (y * median > 0).mean() >= .7:
            use = plausible & (offsets[:, 1] * median > 0)
            delta = axis * offsets[:, 0, None] + cross * offsets[:, 1, None]
            result[use] = np.rint(result[use] + .75 * delta[use])
        if (median <= -2 and (y < 0).mean() >= .65) or np.any(result != points[:, 0]):
            allow_nets = False

    if allow_nets and np.isfinite(votes).all():
        med = np.median(votes, axis=2)
        dev = np.max(_norm(votes - med[:, :, None, :]), axis=(1, 2)) * scale
        together = _norm(med[:, 0] - med[:, 1]) * scale
        delta = med.mean(1)
        length = _norm(delta) * scale
        rel = np.stack(((delta * axis).sum(1), (delta * cross).sum(1)), 1) * scale[:, None] ** 2
        if len(points) <= 5 or np.linalg.norm(np.median(rel, 0)) <= 1.5:
            use = eligible & (together < 2) & (dev < 1.6) & (length < 10) & (length >= 1.5)
            result[use] = np.rint(result[use] + .75 * delta[use])

    safe = ((result >= 0).all(1) & (result < size).all(1)
            & (_norm(result[:, None] - points[:, 1:]).min(1) > 0) & np.isfinite(result).all(1))
    return np.where(safe[:, None], result, points[:, 0])


def _small_mask(axes):
    span = _norm(axes[:, 0]) * 640
    return (span >= 300) & (span < 500)


def _small_positions(points, axes, votes, prior, size):
    """Два уточнителя, обученные на мелких крыльях, заменяют только согласные оценки."""
    scale = 1. / np.maximum(_norm(axes[:, 0]), 1.e-6)
    med = np.median(votes, axis=2)
    delta = med.mean(axis=1)
    disagreement = _norm(med[:, 0] - med[:, 1]) * scale
    spread = _norm(votes - med[:, :, None]).max(axis=(1, 2)) * scale
    target = np.rint(points[:, 0] + .85 * delta)
    # Все допуски приведены к длине 640. Сдвиг отсчитывается от исходной P1,
    # чтобы не сложить две поправки к одному и тому же крылу.
    use = (_small_mask(axes) & (disagreement < 5.) & (spread < 4.)
           & (_norm(delta) * scale < 22.) & np.isfinite(target).all(axis=1)
           & (target >= 0).all(1) & (target < size).all(1)
           & (_norm(target[:, None] - points[:, 1:]).min(axis=1) > 0))
    return np.where(use[:, None], target, prior)


def _scan_positions(points, axes, votes, prior, size):
    """Отмечаем смещение поперёк ячейки, только если его видно на всём скане."""
    span = _norm(axes[:, 0]) * 640
    scale = 640 / np.maximum(span, 1.)
    med = np.median(votes, axis=2)
    delta = med.mean(axis=1)
    disagreement = _norm(med[:, 0] - med[:, 1]) * scale
    spread = _norm(votes - med[:, :, None]).max(axis=(1, 2)) * scale
    use = ((span >= 500) & (span <= 990) & (disagreement < 3.) & (spread < 2.)
           & (_norm(delta) * scale < 14.))
    if use.sum() < 12 or use.sum() < .6 * len(points):
        return prior
    # В системе координат крыла повёрнутые и зеркальные снимки сопоставимы.
    rel = (delta[use, None] * axes[use]).sum(2) * scale[use, None] ** 2
    along, across = np.median(rel, axis=0)
    if abs(along) > 1. or abs(across) < 1.5 or np.mean(rel[:, 1] * across > 0) < .8:
        return prior
    target = np.rint(points[:, 0] + .9 * delta)
    use &= ((target >= 0).all(1) & (target < size).all(1)
            & (_norm(target[:, None] - points[:, 1:]).min(axis=1) > 0))
    return np.where(use[:, None], target, prior)


def _automatic(wing):
    return (len(wing.points) == len(wing.points_stage2) == len(wing.point_sources) == 8
            and all(s in ("stage2", "bbox") for s in wing.point_sources)
            and not any(p.is_manual for p in wing.points + wing.points_stage2)
            and not wing.points_gt and not wing.points_19 and wing.external_tps_row is None
            and not wing.template_points_pending and wing.y_origin != "bottom")


def refine_scan(rgb, wings):
    """Один завершённый скан или отдельная рамка. Ручные точки не участвуют."""
    size = rgb.shape[1::-1]
    selected = [(i, wing.get_active_points()) for i, wing in enumerate(wings) if _automatic(wing)]
    selected = [(i, p) for i, p in selected if local._valid(p, size)]
    if not selected or local._load() is None:
        return wings
    nets = _load()
    if nets is None:
        return wings
    points = np.rint(np.array([p for _, p in selected], dtype=float))
    axes = _axes(points)
    chips, offsets = _samples(rgb, points, axes)
    votes = _predict(chips, axes, nets)
    positions = _resolve(points, axes, offsets, votes, size)
    small = _small_mask(axes)
    if small.any():
        detail = _load(small=True)
        if detail is not None:
            fine_votes = _predict(chips[small], axes[small], detail)
            positions[small] = _small_positions(
                points[small], axes[small], fine_votes, positions[small], size,
            )
    span = _norm(axes[:, 0]) * 640
    large = (span >= 500) & (span <= 990)
    if large.sum() >= 12 and large.sum() >= .6 * len(points):
        specialists = _load(scan=True)
        if specialists is not None:
            extra = np.zeros_like(votes)
            extra[large] = _predict(chips[large], axes[large], specialists)
            positions = _scan_positions(points, axes, extra, positions, size)
    updated = list(wings)
    for (i, original), (x, y) in zip(selected, positions):
        if (x, y) == original[0]:
            continue
        wing = wings[i]
        candidate = replace(wing, points=[WingPoint(float(x), float(y)), *wing.points[1:]],
                            points_stage2=[WingPoint(float(x), float(y)), *wing.points_stage2[1:]])
        candidate.analyze(image_height=size[1], image_width=size[0])
        if candidate.analysis.is_valid:
            updated[i] = candidate
    return updated
