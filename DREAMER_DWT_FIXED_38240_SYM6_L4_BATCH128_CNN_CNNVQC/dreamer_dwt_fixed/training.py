from __future__ import annotations

import csv
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .metrics import binary_metrics


REQUIRED_COMPLETE_FILES = (
    "model.pt",
    "metrics.json",
    "train_history.csv",
    "channel_predictions.csv",
    "trial_vote_predictions.csv",
)


def write_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fold_is_complete(out_dir: Path, requested_epochs: int, signature: dict) -> bool:
    if not all((out_dir / name).is_file() for name in REQUIRED_COMPLETE_FILES):
        return False
    try:
        metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        metrics.get("status") == "complete"
        and int(metrics.get("trained_epochs", 0)) >= requested_epochs
        and metrics.get("signature") == signature
    )


def _atomic_torch_save(value: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def _load_checkpoint(path: Path, device: torch.device) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _make_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _checkpoint_payload(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler,
    epoch: int,
    history: list[dict],
    train_seconds: float,
    signature: dict,
) -> dict:
    value = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "scaler_state": scaler.state_dict(),
        "epoch": epoch,
        "history": history,
        "train_seconds": train_seconds,
        "signature": signature,
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
    }
    if torch.cuda.is_available():
        value["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    return value


def train_with_epoch_resume(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    out_dir: Path,
    epochs: int,
    lr: float,
    weight_decay: float,
    grad_clip: float,
    grad_accum_batches: int,
    amp: bool,
    signature: dict,
    resume: bool,
    log_every: int,
) -> tuple[list[dict], float, int]:
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs)
    )
    amp_enabled = bool(amp and device.type == "cuda")
    scaler = _make_scaler(amp_enabled)
    checkpoint_path = out_dir / "last_checkpoint.pt"
    history: list[dict] = []
    train_seconds = 0.0
    start_epoch = 1

    if resume and checkpoint_path.is_file():
        checkpoint = _load_checkpoint(checkpoint_path, device)
        if checkpoint.get("signature") != signature:
            raise RuntimeError(
                f"Checkpoint configuration differs in {checkpoint_path}. "
                "Use --no-resume to restart this incomplete fold or restore the original arguments."
            )
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        # Allow increasing --epochs while retaining the completed optimizer state.
        scheduler.T_max = max(1, epochs)
        scaler.load_state_dict(checkpoint.get("scaler_state", {}))
        history = list(checkpoint.get("history", []))
        train_seconds = float(checkpoint.get("train_seconds", 0.0))
        start_epoch = int(checkpoint["epoch"]) + 1
        # RNG-state serialization can differ between PyTorch releases.  It is
        # useful for exact reproducibility but must never prevent recovery of
        # the model/optimizer checkpoint itself.
        if "torch_rng_state" in checkpoint:
            try:
                rng_state = checkpoint["torch_rng_state"]
                if not isinstance(rng_state, torch.ByteTensor):
                    rng_state = torch.as_tensor(rng_state, dtype=torch.uint8)
                torch.set_rng_state(rng_state.cpu())
            except (TypeError, RuntimeError, ValueError) as exc:
                print(f"Warning: CPU RNG state was not restored ({exc}); continuing safely.")
        if torch.cuda.is_available() and "cuda_rng_state_all" in checkpoint:
            try:
                torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])
            except (TypeError, RuntimeError, ValueError) as exc:
                print(f"Warning: CUDA RNG state was not restored ({exc}); continuing safely.")
        if "numpy_rng_state" in checkpoint:
            np.random.set_state(checkpoint["numpy_rng_state"])
        if "python_rng_state" in checkpoint:
            random.setstate(checkpoint["python_rng_state"])
        print(f"Resuming {out_dir.name}: epoch {start_epoch}/{epochs}")

    total_batches = len(loader)
    sampler = getattr(loader, "sampler", None)
    for epoch in range(start_epoch, epochs + 1):
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch - 1)
        epoch_start = time.perf_counter()
        model.train()
        loss_sum = 0.0
        correct = 0
        total = 0
        accumulated_trials = 0
        optimizer.zero_grad(set_to_none=True)
        for batch_idx, (x, y, _) in enumerate(loader, start=1):
            if x.ndim != 3 or x.shape[1] != 1:
                raise RuntimeError(f"Expected fixed-length channel batch [B,1,T], got {tuple(x.shape)}")
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            accumulated_trials += 1
            should_step = accumulated_trials == grad_accum_batches or batch_idx == total_batches
            if should_step:
                scaler.unscale_(optimizer)
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(accumulated_trials)
                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                accumulated_trials = 0
            loss_sum += float(loss.detach()) * y.numel()
            correct += int((logits.argmax(dim=1) == y).sum())
            total += y.numel()
            if log_every > 0 and (batch_idx % log_every == 0 or batch_idx == total_batches):
                elapsed = time.perf_counter() - epoch_start
                rate = batch_idx / max(elapsed, 1e-9)
                eta = (total_batches - batch_idx) / max(rate, 1e-9)
                print(
                    f"epoch {epoch:03d}/{epochs} batch {batch_idx:04d}/{total_batches:04d} "
                    f"loss={loss_sum / max(total, 1):.6f} "
                    f"channel_acc={correct / max(total, 1):.4f} eta={eta:.0f}s",
                    flush=True,
                )
        scheduler.step()
        seconds = time.perf_counter() - epoch_start
        train_seconds += seconds
        row = {
            "epoch": epoch,
            "loss": loss_sum / max(total, 1),
            "channel_accuracy": correct / max(total, 1),
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": seconds,
            "batches": total_batches,
        }
        history.append(row)
        _atomic_torch_save(
            _checkpoint_payload(
                model, optimizer, scheduler, scaler, epoch, history, train_seconds, signature
            ),
            checkpoint_path,
        )
        write_csv(history, out_dir / "train_history.csv")
        print(
            f"epoch {epoch:03d}/{epochs} complete loss={row['loss']:.6f} "
            f"channel_acc={row['channel_accuracy']:.4f} seconds={seconds:.1f}",
            flush=True,
        )
    trained_epoch = max([int(row["epoch"]) for row in history], default=0)
    return history, train_seconds, trained_epoch


@torch.inference_mode()
def predict_channels(model: nn.Module, loader: DataLoader, device: torch.device) -> list[dict]:
    model.eval()
    rows: list[dict] = []
    for x, y, meta in loader:
        if x.ndim != 3 or x.shape[1] != 1:
            raise RuntimeError(f"Expected fixed-length channel batch [B,1,T], got {tuple(x.shape)}")
        x = x.to(device, non_blocking=True)
        probability = torch.softmax(model(x), dim=1).cpu().numpy()
        prediction = probability.argmax(axis=1)
        y_np = y.numpy()
        for i in range(len(y_np)):
            rows.append(
                {
                    "subject": f"S{int(meta['subject_idx'][i]) + 1:02d}",
                    "subject_idx": int(meta["subject_idx"][i]),
                    "trial": int(meta["trial_idx"][i]) + 1,
                    "channel": int(meta["channel_idx"][i]) + 1,
                    "score": int(meta["score"][i]),
                    "valid_length": int(meta["valid_length"][i]),
                    "true": int(y_np[i]),
                    "pred": int(prediction[i]),
                    "p0": float(probability[i, 0]),
                    "p1": float(probability[i, 1]),
                }
            )
    return rows


def majority_vote_channels(channel_rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in channel_rows:
        groups[(row["subject"], row["trial"])].append(row)
    output: list[dict] = []
    for (subject, trial), members in sorted(groups.items()):
        if len(members) != 14:
            raise ValueError(f"Expected 14 channels for {subject}/trial {trial}, got {len(members)}")
        true_values = {int(row["true"]) for row in members}
        score_values = {int(row["score"]) for row in members}
        if len(true_values) != 1 or len(score_values) != 1:
            raise ValueError(f"Inconsistent labels for {subject}/trial {trial}")
        votes_0 = sum(int(row["pred"]) == 0 for row in members)
        votes_1 = len(members) - votes_0
        # Exact old RAR policy: np.argmax chooses class 0 if the 14 votes tie 7-7.
        prediction = int(np.argmax(np.asarray([votes_0, votes_1])))
        mean_p1 = float(np.mean([float(row["p1"]) for row in members]))
        output.append(
            {
                "subject": subject,
                "trial": trial,
                "score": next(iter(score_values)),
                "true": next(iter(true_values)),
                "pred": prediction,
                "p0": 1.0 - mean_p1,
                "p1": mean_p1,
                "votes_0": votes_0,
                "votes_1": votes_1,
                "n_channels": len(members),
                "tie_policy": "class_0" if votes_0 == votes_1 else "not_needed",
            }
        )
    return output


def metrics_from_rows(rows: list[dict]) -> dict:
    return binary_metrics(
        [int(row["true"]) for row in rows],
        [int(row["pred"]) for row in rows],
        [float(row["p1"]) for row in rows],
    )


def train_and_test_fold(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    out_dir: Path,
    epochs: int,
    lr: float,
    weight_decay: float,
    grad_clip: float,
    grad_accum_batches: int,
    amp: bool,
    signature: dict,
    resume: bool,
    log_every: int,
    balance_report: dict,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(balance_report, out_dir / "balance_report.json")
    model = model.to(device)
    history, train_seconds, trained_epoch = train_with_epoch_resume(
        model,
        train_loader,
        device,
        out_dir,
        epochs,
        lr,
        weight_decay,
        grad_clip,
        grad_accum_batches,
        amp,
        signature,
        resume,
        log_every,
    )
    _atomic_torch_save(
        {"model_state": model.state_dict(), "trained_epochs": trained_epoch, "signature": signature},
        out_dir / "model.pt",
    )
    channel_rows = predict_channels(model, test_loader, device)
    trial_rows = majority_vote_channels(channel_rows)
    metrics = {
        "status": "complete",
        "trained_epochs": trained_epoch,
        "train_seconds": train_seconds,
        "signature": signature,
        "balance": balance_report,
        "channel": metrics_from_rows(channel_rows),
        "trial_vote": metrics_from_rows(trial_rows),
    }
    write_csv(channel_rows, out_dir / "channel_predictions.csv")
    write_csv(trial_rows, out_dir / "trial_vote_predictions.csv")
    write_json(metrics, out_dir / "metrics.json")
    return metrics
