"""Exact 3-level U-Net family used by the released BraTS 2024 winner."""

from __future__ import annotations

import torch
import torch.nn as nn


class DownBlock(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv3d(in_features, out_features, kernel_size=3),
            nn.InstanceNorm3d(out_features),
            nn.ReflectionPad3d(1),
            nn.PReLU(out_features),
            nn.Conv3d(out_features, out_features, kernel_size=3),
            nn.InstanceNorm3d(out_features),
            nn.ReflectionPad3d(1),
            nn.PReLU(out_features),
        )
        self.pool = nn.Conv3d(out_features, out_features, kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        skip = self.convs(x)
        return self.pool(skip), skip


class BridgeBlock(nn.Module):
    def __init__(self, features: int, dropout: float = 0.5):
        super().__init__()
        # The released container uses nn.Dropout() here (p=0.5), despite the paper saying 0.2.
        self.convs = nn.Sequential(
            nn.Conv3d(features, features * 2, kernel_size=3),
            nn.InstanceNorm3d(features * 2),
            nn.ReflectionPad3d(1),
            nn.Dropout(dropout),
            nn.ReLU(inplace=True),
            nn.Conv3d(features * 2, features, kernel_size=3),
            nn.InstanceNorm3d(features),
            nn.ReflectionPad3d(1),
            nn.Dropout(dropout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.convs(x)


class UpBlock(nn.Module):
    def __init__(self, in_features: int, out_features: int, dropout: float):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_features, in_features, kernel_size=2, stride=2)
        self.convs = nn.Sequential(
            nn.Conv3d(2 * in_features, in_features, kernel_size=3),
            nn.InstanceNorm3d(in_features),
            nn.ReflectionPad3d(1),
            nn.PReLU(in_features),
            nn.Conv3d(in_features, out_features, kernel_size=3),
            nn.InstanceNorm3d(out_features),
            nn.ReflectionPad3d(1),
            nn.PReLU(out_features),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return self.convs(torch.cat((self.up(x), skip), dim=1))


class WinnerUNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 1,
        channels: int = 32,
        levels: int = 3,
        up_dropout: float = 0.2,
        bridge_dropout: float = 0.5,
    ):
        super().__init__()
        if levels != 3:
            raise ValueError("the released winner uses exactly three down/up levels")
        downs = []
        features = in_channels
        width = channels
        for _ in range(levels):
            downs.append(DownBlock(features, width))
            features = width
            width *= 2
        self.downs = nn.ModuleList(downs)
        self.bridge = BridgeBlock(features, bridge_dropout)

        ups = []
        for index in range(levels):
            out_features = features // 2
            dropout = up_dropout if index != levels - 1 else 0.0
            ups.append(UpBlock(features, out_features, dropout))
            features = out_features
        self.ups = nn.ModuleList(ups)
        self.output = nn.Sequential(nn.Conv3d(features, out_channels, kernel_size=1), nn.Tanh())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for down in self.downs:
            x, skip = down(x)
            skips.append(skip)
        x = self.bridge(x)
        for index, up in enumerate(self.ups):
            x = up(x, skips[-index - 1])
        return self.output(x)


def build_winner_model(channels: int = 32) -> WinnerUNet:
    """Build the local winner family at an explicitly selected base width."""
    if channels not in (32, 64):
        raise ValueError(f"supported base widths are 32 and 64, got {channels}")
    return WinnerUNet(
        in_channels=2,
        out_channels=1,
        channels=channels,
        levels=3,
        up_dropout=0.2,
        bridge_dropout=0.5,
    )
