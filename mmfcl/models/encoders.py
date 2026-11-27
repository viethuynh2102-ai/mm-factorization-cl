"""Modality encoders. Every encoder exposes `.out_dim` and maps an input batch to (B, out_dim).

    image : resnet18 / resnet50 (torchvision, from scratch; `cifar_stem` for 32px),
            convnet (small AlexNet-like, for 64px Trifeature), vit_small (timm, optional)
    vector: mlp
    text  : text_transformer (pre-LN Transformer over token ids, <cls> pooling)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MLPEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 512, out_dim: int = 256, layers: int = 3, **_):
        super().__init__()
        mods, d = [], in_dim
        for _ in range(layers - 1):
            mods += [nn.Linear(d, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True)]
            d = hidden
        mods.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*mods)
        self.out_dim = out_dim

    def forward(self, x):
        return self.net(x)


class ConvNet(nn.Module):
    """Small AlexNet-style CNN (CoMM uses AlexNet on Trifeature)."""

    def __init__(self, width: int = 64, out_dim: int = 512, **_):
        super().__init__()
        w = width

        def block(i, o, k, s):
            return [nn.Conv2d(i, o, k, s, k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]

        self.net = nn.Sequential(*block(3, w, 5, 2), *block(w, 2 * w, 3, 2), *block(2 * w, 4 * w, 3, 2),
                                 *block(4 * w, 4 * w, 3, 1), *block(4 * w, out_dim, 3, 2),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.out_dim = out_dim

    def forward(self, x):
        return self.net(x)


class ResNetEncoder(nn.Module):
    def __init__(self, depth: int = 18, cifar_stem: bool = False, pretrained: bool = False, **_):
        super().__init__()
        import torchvision

        ctor = {18: torchvision.models.resnet18, 34: torchvision.models.resnet34, 50: torchvision.models.resnet50}[depth]
        weights = "IMAGENET1K_V1" if pretrained else None
        net = ctor(weights=weights)
        if cifar_stem:
            net.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
            net.maxpool = nn.Identity()
        self.out_dim = net.fc.in_features
        net.fc = nn.Identity()
        self.net = net

    def forward(self, x):
        return self.net(x)


class ViTEncoder(nn.Module):
    def __init__(self, name: str = "vit_small_patch16_224", img_size: int = 128, patch_size: int = 16, **_):
        super().__init__()
        import timm

        self.net = timm.create_model(name, pretrained=False, num_classes=0, img_size=img_size, patch_size=patch_size)
        self.out_dim = self.net.num_features

    def forward(self, x):
        return self.net(x)


class TextTransformer(nn.Module):
    def __init__(self, vocab_size: int, width: int = 256, layers: int = 4, heads: int = 4,
                 max_len: int = 64, dropout: float = 0.0, **_):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, width, padding_idx=0)
        self.pos = nn.Parameter(torch.zeros(1, max_len, width))
        nn.init.normal_(self.pos, std=0.01)
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(width)
        self.out_dim = width
        self.max_len = max_len

    def forward(self, tokens: dict):
        ids = tokens["input_ids"][:, : self.max_len]
        mask = tokens["attention_mask"][:, : self.max_len]
        x = self.tok(ids) + self.pos[:, : ids.shape[1]]
        x = self.enc(x, src_key_padding_mask=mask == 0)
        return self.ln(x[:, 0])  # <cls>


def build_encoder(spec: dict, kind: str, info: dict, modality: str) -> nn.Module:
    spec = dict(spec or {})
    name = spec.pop("name", None)
    if name is None:
        name = {"image": "resnet18", "vector": "mlp", "text": "text_transformer"}[kind]
    if name == "mlp":
        return MLPEncoder(info["input_dims"][modality], **spec)
    if name == "convnet":
        return ConvNet(**spec)
    if name in ("resnet18", "resnet34", "resnet50"):
        return ResNetEncoder(int(name[6:]), **spec)
    if name == "vit_small":
        return ViTEncoder(img_size=info.get("image_size", 128), **spec)
    if name == "text_transformer":
        return TextTransformer(info["vocab_size"], **spec)
    raise ValueError(f"unknown encoder {name!r}")
