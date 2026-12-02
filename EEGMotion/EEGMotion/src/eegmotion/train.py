from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .metrics import classification_metrics
from .voting import majority_vote_trials


def train_one_fold(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    grad_clip: float,
    out_dir: Path,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    history = []
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for x, y, _ in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            total_loss += float(loss.detach()) * y.numel()
            correct += int((logits.argmax(dim=1) == y).sum().item())
            total += y.numel()
        scheduler.step()
        row = {
            "epoch": epoch,
            "loss": total_loss / max(total, 1),
            "accuracy": correct / max(total, 1),
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(
                f"epoch {epoch:03d}/{epochs} "
                f"loss={row['loss']:.5f} train_acc={row['accuracy']:.4f} lr={row['lr']:.2e}"
            )

    train_seconds = time.perf_counter() - t0
    torch.save({"model_state": model.state_dict()}, out_dir / "model.pt")
    _write_csv(history, out_dir / "train_history.csv")

    channel_rows = predict_channels(model, test_loader, device)
    voted_rows = majority_vote_trials(channel_rows, n_classes=4)

    channel_metrics = classification_metrics(
        [r["true"] for r in channel_rows], [r["pred"] for r in channel_rows]
    )
    vote_metrics = classification_metrics(
        [r["true"] for r in voted_rows], [r["pred"] for r in voted_rows]
    )
    _write_csv(channel_rows, out_dir / "channel_predictions.csv")
    _write_csv(voted_rows, out_dir / "trial_vote_predictions.csv")
    return {
        "train_seconds": train_seconds,
        "channel": channel_metrics,
        "vote": vote_metrics,
    }


@torch.inference_mode()
def predict_channels(model: nn.Module, loader: DataLoader, device: torch.device) -> list[dict]:
    model.eval()
    rows: list[dict] = []
    for x, y, meta in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        pred = probs.argmax(axis=1)
        y_np = np.asarray(y)
        batch_size = len(y_np)
        for i in range(batch_size):
            # DataLoader collates dict values into list/tensors.
            subject = meta["subject"][i]
            game = meta["game"][i]
            ch = int(meta["channel_idx"][i])
            rows.append(
                {
                    "subject": subject,
                    "game": game,
                    "channel_idx": ch,
                    "true": int(y_np[i]),
                    "pred": int(pred[i]),
                    **{f"p{c}": float(probs[i, c]) for c in range(probs.shape[1])},
                }
            )
    return rows


def _write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # Serialize list values (e.g. votes) as compact strings.
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in rows:
            w.writerow({k: row[k] for k in keys})
