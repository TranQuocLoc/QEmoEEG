import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eegmotion.models import CNNBaseline, CNNVQC


def test_model_shapes():
    x = torch.randn(2, 1, 2048)
    assert CNNBaseline()(x).shape == (2, 4)
    y = CNNVQC()(x)
    assert y.shape == (2, 4)
    y.mean().backward()
