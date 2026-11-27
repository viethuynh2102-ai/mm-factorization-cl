"""Batched, per-sample-random image augmentation on the GPU.

Colab has 2 CPU cores, so torchvision per-image transforms starve the GPU. Here the
DataLoader only ships uint8 tensors and every SimCLR-style op runs on the whole batch:
    random resized crop + horizontal flip   (one affine grid_sample)
    color jitter (brightness, contrast, saturation, hue) with prob p, random grayscale
    gaussian blur with per-sample sigma (grouped separable conv)
"""
from __future__ import annotations

import math
from typing import Sequence, Tuple

import torch
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _gray(x: torch.Tensor) -> torch.Tensor:
    return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])


def rgb_to_hsv(x: torch.Tensor) -> torch.Tensor:
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    maxc, _ = x.max(1)
    minc, _ = x.min(1)
    v = maxc
    delta = maxc - minc
    s = delta / (maxc + 1e-8)
    dc = delta + 1e-8
    rc, gc, bc = (maxc - r) / dc, (maxc - g) / dc, (maxc - b) / dc
    h = torch.where(maxc == r, bc - gc, torch.where(maxc == g, 2.0 + rc - bc, 4.0 + gc - rc))
    h = (h / 6.0) % 1.0
    h = torch.where(delta > 0, h, torch.zeros_like(h))
    return torch.stack([h, s, v], 1)


def hsv_to_rgb(x: torch.Tensor) -> torch.Tensor:
    h, s, v = x[:, 0], x[:, 1], x[:, 2]
    i = torch.floor(h * 6.0)
    f = h * 6.0 - i
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    i = i.long() % 6
    r = torch.stack([v, q, p, p, t, v], 1).gather(1, i.unsqueeze(1)).squeeze(1)
    g = torch.stack([t, v, v, q, p, p], 1).gather(1, i.unsqueeze(1)).squeeze(1)
    b = torch.stack([p, p, t, v, v, q], 1).gather(1, i.unsqueeze(1)).squeeze(1)
    return torch.stack([r, g, b], 1)


def _u(b, lo, hi, device):
    return torch.empty(b, device=device).uniform_(lo, hi)


class GPUImageAugment:
    def __init__(self, out_size: int, crop_scale: Tuple[float, float] = (0.08, 1.0),
                 crop_ratio: Tuple[float, float] = (3 / 4, 4 / 3), flip_p: float = 0.5,
                 jitter_p: float = 0.8, brightness: float = 0.4, contrast: float = 0.4,
                 saturation: float = 0.4, hue: float = 0.1, gray_p: float = 0.2,
                 blur_p: float = 0.0, blur_sigma: Tuple[float, float] = (0.1, 2.0),
                 mean: Sequence[float] = IMAGENET_MEAN, std: Sequence[float] = IMAGENET_STD, **_):
        self.out_size = out_size
        self.crop_scale, self.crop_ratio, self.flip_p = tuple(crop_scale), tuple(crop_ratio), flip_p
        self.jitter_p, self.bri, self.con, self.sat, self.hue = jitter_p, brightness, contrast, saturation, hue
        self.gray_p, self.blur_p, self.blur_sigma = gray_p, blur_p, tuple(blur_sigma)
        self.mean, self.std = torch.tensor(mean).view(1, 3, 1, 1), torch.tensor(std).view(1, 3, 1, 1)

    # -- geometry -------------------------------------------------------------
    def _crop_flip(self, x: torch.Tensor) -> torch.Tensor:
        b, dev = x.shape[0], x.device
        lo, hi = self.crop_scale
        if lo >= 1.0 and self.flip_p == 0:
            return x if x.shape[-1] == self.out_size else F.interpolate(x, self.out_size, mode="bilinear",
                                                                        align_corners=False, antialias=True)
        area = _u(b, lo, hi, dev)
        logr = _u(b, math.log(self.crop_ratio[0]), math.log(self.crop_ratio[1]), dev)
        ratio = torch.exp(logr) if lo < 1.0 else torch.ones_like(logr)  # no crop -> keep aspect
        w = torch.sqrt(area * ratio).clamp(max=1.0)
        h = torch.sqrt(area / ratio).clamp(max=1.0)
        cx = (torch.rand(b, device=dev) * 2 - 1) * (1 - w)
        cy = (torch.rand(b, device=dev) * 2 - 1) * (1 - h)
        flip = torch.where(torch.rand(b, device=dev) < self.flip_p, -1.0, 1.0)
        theta = torch.zeros(b, 2, 3, device=dev)
        theta[:, 0, 0] = w * flip
        theta[:, 0, 2] = cx
        theta[:, 1, 1] = h
        theta[:, 1, 2] = cy
        # downsample first if the crop is much larger than the output (cheap anti-aliasing)
        if x.shape[-1] > 2 * self.out_size:
            x = F.interpolate(x, 2 * self.out_size, mode="bilinear", align_corners=False, antialias=True)
        grid = F.affine_grid(theta, (b, 3, self.out_size, self.out_size), align_corners=False)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    # -- color ----------------------------------------------------------------
    def _jitter(self, x: torch.Tensor) -> torch.Tensor:
        b, dev = x.shape[0], x.device
        y = x
        if self.bri > 0:
            y = (y * _u(b, 1 - self.bri, 1 + self.bri, dev).view(b, 1, 1, 1)).clamp(0, 1)
        if self.con > 0:
            m = _gray(y).mean((1, 2, 3), keepdim=True)
            y = ((y - m) * _u(b, 1 - self.con, 1 + self.con, dev).view(b, 1, 1, 1) + m).clamp(0, 1)
        if self.sat > 0:
            g = _gray(y)
            y = ((y - g) * _u(b, 1 - self.sat, 1 + self.sat, dev).view(b, 1, 1, 1) + g).clamp(0, 1)
        if self.hue > 0:
            hsv = rgb_to_hsv(y)
            hsv[:, 0] = (hsv[:, 0] + _u(b, -self.hue, self.hue, dev).view(b, 1, 1)) % 1.0
            y = hsv_to_rgb(hsv).clamp(0, 1)
        apply = (torch.rand(b, device=dev) < self.jitter_p).view(b, 1, 1, 1)
        return torch.where(apply, y, x)

    def _grayscale(self, x):
        apply = (torch.rand(x.shape[0], device=x.device) < self.gray_p).view(-1, 1, 1, 1)
        return torch.where(apply, _gray(x).expand_as(x), x)

    def _blur(self, x):
        b, c, hgt, wid = x.shape
        k = max(3, int(0.1 * self.out_size) // 2 * 2 + 1)
        sigma = _u(b, *self.blur_sigma, x.device)
        r = torch.arange(k, device=x.device, dtype=x.dtype) - k // 2
        ker = torch.exp(-(r.view(1, -1) ** 2) / (2 * sigma.view(-1, 1) ** 2))
        ker = (ker / ker.sum(1, keepdim=True)).repeat_interleave(c, 0)  # (b*c, k)
        y = x.reshape(1, b * c, hgt, wid)
        y = F.conv2d(F.pad(y, (k // 2, k // 2, 0, 0), mode="reflect"), ker.view(b * c, 1, 1, k), groups=b * c)
        y = F.conv2d(F.pad(y, (0, 0, k // 2, k // 2), mode="reflect"), ker.view(b * c, 1, k, 1), groups=b * c)
        y = y.view(b, c, hgt, wid)
        apply = (torch.rand(b, device=x.device) < self.blur_p).view(b, 1, 1, 1)
        return torch.where(apply, y, x)

    def normalize(self, x):
        return (x - self.mean.to(x.device)) / self.std.to(x.device)

    @torch.no_grad()
    def __call__(self, x_uint8: torch.Tensor) -> torch.Tensor:
        x = x_uint8.float() / 255.0 if x_uint8.dtype == torch.uint8 else x_uint8
        x = self._crop_flip(x)
        if self.jitter_p > 0:
            x = self._jitter(x)
        if self.gray_p > 0:
            x = self._grayscale(x)
        if self.blur_p > 0:
            x = self._blur(x)
        return self.normalize(x)

    @torch.no_grad()
    def eval(self, x_uint8: torch.Tensor) -> torch.Tensor:
        x = x_uint8.float() / 255.0 if x_uint8.dtype == torch.uint8 else x_uint8
        if x.shape[-1] != self.out_size:
            x = F.interpolate(x, self.out_size, mode="bilinear", align_corners=False, antialias=True)
        return self.normalize(x)


class VectorAugment:
    """Gaussian noise + random feature dropout for vector modalities (synthetic data)."""

    def __init__(self, sigma: float = 0.1, drop_p: float = 0.1, **_):
        self.sigma, self.drop_p = sigma, drop_p

    @torch.no_grad()
    def __call__(self, x):
        x = x + self.sigma * torch.randn_like(x)
        if self.drop_p > 0:
            x = x * (torch.rand_like(x) > self.drop_p).float() / (1 - self.drop_p)
        return x

    def eval(self, x):
        return x
