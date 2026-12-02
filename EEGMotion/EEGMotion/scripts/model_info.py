#!/usr/bin/env python3
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eegmotion.models import CNNBaseline, CNNVQC  # noqa
from eegmotion.utils import count_parameters  # noqa

for name, model in [("baseline", CNNBaseline()), ("vqc", CNNVQC())]:
    p = count_parameters(model)
    with torch.inference_mode():
        y = model(torch.randn(2, 1, 38252))
    print(f"{name:8s}: total={p['total']:,} trainable={p['trainable']:,} output={tuple(y.shape)}")
