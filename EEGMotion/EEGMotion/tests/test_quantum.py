import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eegmotion.models.quantum import AmplitudeEncoding6Qubit, VQC6Qubit


def test_amplitude_norm_and_vqc_grad():
    x = torch.randn(4, 64, requires_grad=True)
    state = AmplitudeEncoding6Qubit()(x)
    assert torch.allclose((state.abs() ** 2).sum(dim=1), torch.ones(4), atol=1e-5)
    vqc = VQC6Qubit(n_layers=2)
    q = vqc(state)
    assert q.shape == (4, 6)
    loss = q.square().mean()
    loss.backward()
    assert vqc.theta.grad is not None
    assert torch.isfinite(vqc.theta.grad).all()
