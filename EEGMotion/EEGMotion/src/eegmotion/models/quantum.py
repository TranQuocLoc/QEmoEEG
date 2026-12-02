from __future__ import annotations

import math

import torch
from torch import nn

from .cnn import LiteEEGBackbone


class AmplitudeEncoding6Qubit(nn.Module):
    """Map a real 64-D vector to amplitudes of a 6-qubit state.

    2^6 = 64, so no extra trainable compression is needed after the CNN's 64-D output.
    """

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != 64:
            raise ValueError(f"Amplitude encoding expects [B,64], got {tuple(x.shape)}")
        norm = torch.linalg.vector_norm(x, dim=1, keepdim=True).clamp_min(self.eps)
        amps = x / norm
        return amps.to(torch.complex64)


def _apply_single_qubit_gate(state: torch.Tensor, gate: torch.Tensor, qubit: int) -> torch.Tensor:
    """Apply shared 2x2 gate to qubit q (q=0 is least-significant bit)."""
    b, dim = state.shape
    step = 1 << qubit
    if dim % (2 * step) != 0:
        raise ValueError("State dimension incompatible with qubit index")
    x = state.reshape(b, -1, 2, step)
    a = x[:, :, 0, :]
    c = x[:, :, 1, :]
    out0 = gate[0, 0] * a + gate[0, 1] * c
    out1 = gate[1, 0] * a + gate[1, 1] * c
    return torch.stack((out0, out1), dim=2).reshape(b, dim)


def _ry(theta: torch.Tensor) -> torch.Tensor:
    half = theta / 2
    c = torch.cos(half)
    s = torch.sin(half)
    return torch.stack(
        [torch.stack([c, -s]), torch.stack([s, c])]
    ).to(torch.complex64)


def _rz(theta: torch.Tensor) -> torch.Tensor:
    half = theta / 2
    z = torch.zeros((), dtype=torch.complex64, device=theta.device)
    p0 = torch.exp((-0.5j * theta).to(torch.complex64))
    p1 = torch.exp((0.5j * theta).to(torch.complex64))
    return torch.stack([torch.stack([p0, z]), torch.stack([z, p1])])


class VQC6Qubit(nn.Module):
    """Differentiable 6-qubit, 2-layer statevector VQC implemented only in PyTorch.

    Each variational layer: RY + RZ on every qubit, followed by a CNOT ring.
    Readout: <Z_q> for q=0..5 -> six real observables.
    """

    def __init__(self, n_layers: int = 2, n_qubits: int = 6):
        super().__init__()
        if n_qubits != 6:
            raise ValueError("This project fixes n_qubits=6 for 64-D amplitude encoding")
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.theta = nn.Parameter(0.02 * torch.randn(n_layers, n_qubits, 2))

        dim = 1 << n_qubits
        idx = torch.arange(dim, dtype=torch.long)
        for q in range(n_qubits):
            signs = 1.0 - 2.0 * ((idx >> q) & 1).float()
            self.register_buffer(f"zsign_{q}", signs, persistent=False)
        for control in range(n_qubits):
            target = (control + 1) % n_qubits
            mask = ((idx >> control) & 1).bool()
            perm = idx.clone()
            perm[mask] = perm[mask] ^ (1 << target)
            self.register_buffer(f"cnot_{control}_{target}", perm, persistent=False)

    def _cnot(self, state: torch.Tensor, control: int, target: int) -> torch.Tensor:
        perm = getattr(self, f"cnot_{control}_{target}")
        return state.index_select(1, perm)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        if state.ndim != 2 or state.shape[1] != 64:
            raise ValueError(f"VQC expects [B,64] statevector, got {tuple(state.shape)}")
        for layer in range(self.n_layers):
            for q in range(self.n_qubits):
                state = _apply_single_qubit_gate(state, _ry(self.theta[layer, q, 0]), q)
                state = _apply_single_qubit_gate(state, _rz(self.theta[layer, q, 1]), q)
            for control in range(self.n_qubits):
                target = (control + 1) % self.n_qubits
                state = self._cnot(state, control, target)

        probs = state.real.square() + state.imag.square()
        exps = []
        for q in range(self.n_qubits):
            sign = getattr(self, f"zsign_{q}").to(probs.dtype)
            exps.append((probs * sign).sum(dim=1))
        return torch.stack(exps, dim=1)


class CNNVQC(nn.Module):
    """Proposed: CNN -> 64-D -> amplitude encoding -> 6q VQC x2 -> 4 classes."""

    def __init__(
        self,
        num_classes: int = 4,
        feature_dim: int = 64,
        dropout: float = 0.15,
        vqc_layers: int = 2,
    ):
        super().__init__()
        if feature_dim != 64:
            raise ValueError("feature_dim must be 64 because amplitude encoding uses 6 qubits")
        self.backbone = LiteEEGBackbone(feature_dim=64, dropout=dropout)
        self.amplitude = AmplitudeEncoding6Qubit()
        self.vqc = VQC6Qubit(n_layers=vqc_layers, n_qubits=6)
        self.classifier = nn.Linear(6, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.backbone(x)
        state = self.amplitude(z)
        q = self.vqc(state)
        return self.classifier(q)
