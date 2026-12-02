from __future__ import annotations

import sys
from pathlib import Path

from torch import nn


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) in sys.path:
    sys.path.remove(str(SOURCE_ROOT))
sys.path.insert(0, str(SOURCE_ROOT))

from eegmotion.models import CNNBaseline, CNNVQC  # noqa: E402


def build_model(model_name: str, dropout: float) -> nn.Module:
    """Use the unchanged original RAR model with input [B,1,T]."""
    if model_name == "baseline":
        return CNNBaseline(num_classes=2, feature_dim=64, dropout=dropout)
    if model_name == "vqc":
        return CNNVQC(
            num_classes=2,
            feature_dim=64,
            dropout=dropout,
            vqc_layers=2,
        )
    raise ValueError("model_name must be baseline or vqc")
