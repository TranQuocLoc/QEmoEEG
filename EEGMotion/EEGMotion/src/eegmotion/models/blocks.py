from __future__ import annotations

import torch
from torch import nn


class DepthwiseSeparableConv1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, stride: int = 1):
        super().__init__()
        pad = kernel_size // 2
        self.dw = nn.Conv1d(
            in_ch,
            in_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=pad,
            groups=in_ch,
            bias=False,
        )
        self.pw = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.pw(self.dw(x))))


class LiteResBlock1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 2):
        super().__init__()
        self.conv1 = DepthwiseSeparableConv1d(in_ch, out_ch, 9, stride=stride)
        self.dw2 = nn.Conv1d(out_ch, out_ch, 7, padding=3, groups=out_ch, bias=False)
        self.pw2 = nn.Conv1d(out_ch, out_ch, 1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.shortcut = (
            nn.Identity()
            if in_ch == out_ch and stride == 1
            else nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn2(self.pw2(self.dw2(out)))
        return self.act(out + identity)
