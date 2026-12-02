#!/usr/bin/env python3
from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader

from .config import BAND_CHOICES, DEFAULT_CACHE_DIR
from .dataset import DreamerFullRecordChannelDataset
from .model import build_model
from .utils import trainable_parameters


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate full-record cache and original models")
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    print(f"torch={torch.__version__} device={device}")

    for band in BAND_CHOICES:
        dataset = DreamerFullRecordChannelDataset(args.cache_dir, [0], "arousal", band)
        batch, _, _ = next(iter(DataLoader(dataset, batch_size=128, shuffle=False, num_workers=0)))
        batch = batch.to(device)
        for model_name in ("baseline", "vqc"):
            model = build_model(model_name, 0.15).to(device).eval()
            with torch.inference_mode():
                output = model(batch)
            if output.shape != (batch.shape[0], 2) or not torch.isfinite(output).all():
                raise RuntimeError(
                    f"Invalid output for {model_name}/{band}: {tuple(output.shape)}"
                )
            print(
                f"OK model={model_name:8s} band={band:8s} "
                f"input={tuple(batch.shape)} output={tuple(output.shape)} "
                f"params={trainable_parameters(model):,}"
            )
        dataset.close()
    print("All fixed-length interpolated full-record channel-vote configurations are compatible.")


if __name__ == "__main__":
    main()
