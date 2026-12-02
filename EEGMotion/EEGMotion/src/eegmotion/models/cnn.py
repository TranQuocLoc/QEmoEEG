from __future__ import annotations

import torch
from torch import nn

from .blocks import LiteResBlock1d


class LiteEEGBackbone(nn.Module):
    """Lightweight 1-D CNN: token stem -> 3 residual blocks -> 64-D vector."""

    def __init__(self, feature_dim: int = 64, dropout: float = 0.15):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=31, stride=8, padding=15, bias=False),
            nn.BatchNorm1d(16),
            nn.SiLU(inplace=True),
        )
        self.resblocks = nn.Sequential(
            LiteResBlock1d(16, 24, stride=2),
            LiteResBlock1d(24, 32, stride=2),
            LiteResBlock1d(32, 48, stride=2),
        )
        self.to_token = nn.Sequential(
            nn.Conv1d(48, 64, kernel_size=1, bias=False),
            nn.BatchNorm1d(64),
            nn.SiLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.resblocks(x)
        x = self.to_token(x)
        x = self.pool(x)
        return self.proj(x)


class CNNBaseline(nn.Module):
    """Baseline: full EEG channel -> CNN 64 features -> linear 4-class head."""

    def __init__(self, num_classes: int = 4, feature_dim: int = 64, dropout: float = 0.15):
        super().__init__()
        self.backbone = LiteEEGBackbone(feature_dim=feature_dim, dropout=dropout)
        self.classifier = nn.Linear(feature_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.backbone(x)
        return self.classifier(z)
