#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eegmotion.config import DEFAULT_DATA_ROOT, DEFAULT_PROJECT_ROOT, DEFAULT_RESULTS_ROOT, SUBJECTS  # noqa: E402
from eegmotion.data import GameEmoChannelDataset, build_cache  # noqa: E402
from eegmotion.metrics import classification_metrics  # noqa: E402
from eegmotion.models import CNNBaseline, CNNVQC  # noqa: E402
from eegmotion.train import train_one_fold  # noqa: E402
from eegmotion.utils import count_parameters, save_json, seed_everything  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description="GAMEEMO 28-fold LOSO: CNN baseline vs CNN+6q VQC")
    ap.add_argument("--model", choices=["baseline", "vqc"], required=True)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument(
        "--cache",
        type=Path,
        default=DEFAULT_PROJECT_ROOT / ".cache" / "gameemo_preprocessed_38252.npy",
    )
    ap.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--normalization", choices=["zscore", "robust", "none"], default="zscore")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--fold", default="all", help="all, S01..S28, or integer 1..28")
    ap.add_argument("--deterministic", action="store_true")
    return ap.parse_args()


def make_model(name: str, dropout: float):
    if name == "baseline":
        return CNNBaseline(num_classes=4, feature_dim=64, dropout=dropout)
    return CNNVQC(num_classes=4, feature_dim=64, dropout=dropout, vqc_layers=2)


def fold_indices(spec: str) -> list[int]:
    if spec.lower() == "all":
        return list(range(28))
    if spec.upper().startswith("S"):
        return [SUBJECTS.index(spec.upper())]
    i = int(spec)
    if not 1 <= i <= 28:
        raise ValueError("--fold must be all, S01..S28, or 1..28")
    return [i - 1]


def aggregate_prediction_csv(run_dir: Path):
    import csv

    all_channel, all_vote = [], []
    for fold_dir in sorted(run_dir.glob("fold_S*")):
        for name, dest in [("channel_predictions.csv", all_channel), ("trial_vote_predictions.csv", all_vote)]:
            p = fold_dir / name
            if p.exists():
                with p.open(newline="", encoding="utf-8") as f:
                    dest.extend(list(csv.DictReader(f)))
    if not all_channel or not all_vote:
        return None
    ch_m = classification_metrics([int(r["true"]) for r in all_channel], [int(r["pred"]) for r in all_channel])
    vo_m = classification_metrics([int(r["true"]) for r in all_vote], [int(r["pred"]) for r in all_vote])
    result = {"n_channel_samples": len(all_channel), "n_trial_votes": len(all_vote), "channel": ch_m, "vote": vo_m}
    save_json(result, run_dir / "aggregate_metrics.json")
    return result


def main():
    args = parse_args()
    seed_everything(args.seed, deterministic=args.deterministic)
    if not args.cache.exists():
        print("Cache not found; building from preprocessed GAMEEMO files...")
        build_cache(args.data_root, args.cache)

    device = torch.device(args.device)
    run_dir = args.results_root / args.model / f"seed_{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    probe = make_model(args.model, args.dropout)
    params = count_parameters(probe)
    print(f"model={args.model} device={device} params={params}")
    save_json(vars(args) | {"data_root": str(args.data_root), "cache": str(args.cache), "results_root": str(args.results_root), "parameters": params}, run_dir / "config.json")
    del probe

    for test_si in fold_indices(args.fold):
        fold_seed = args.seed + test_si
        seed_everything(fold_seed, deterministic=args.deterministic)
        test_subject = SUBJECTS[test_si]
        print("\n" + "=" * 80)
        print(f"LOSO fold {test_si + 1:02d}/28: test={test_subject}; train=other 27 subjects")
        print("=" * 80)

        train_subjects = [i for i in range(28) if i != test_si]
        train_ds = GameEmoChannelDataset(args.cache, train_subjects, normalization=args.normalization)
        test_ds = GameEmoChannelDataset(args.cache, [test_si], normalization=args.normalization)
        g = torch.Generator().manual_seed(fold_seed)
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            persistent_workers=args.num_workers > 0,
            generator=g,
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            persistent_workers=args.num_workers > 0,
        )
        model = make_model(args.model, args.dropout)
        fold_dir = run_dir / f"fold_{test_subject}"
        metrics = train_one_fold(
            model,
            train_loader,
            test_loader,
            device,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            out_dir=fold_dir,
        )
        save_json(metrics, fold_dir / "metrics.json")
        print(
            f"{test_subject}: channel_acc={metrics['channel']['accuracy']:.4f} "
            f"vote_acc={metrics['vote']['accuracy']:.4f} "
            f"vote_f1={metrics['vote']['f1_macro']:.4f}"
        )
        del model, train_loader, test_loader, train_ds, test_ds
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    agg = aggregate_prediction_csv(run_dir)
    if agg:
        print("\nAggregate across completed folds:")
        print(
            f"channel: ACC={agg['channel']['accuracy']:.4f}, F1={agg['channel']['f1_macro']:.4f}; "
            f"vote: ACC={agg['vote']['accuracy']:.4f}, F1={agg['vote']['f1_macro']:.4f}"
        )


if __name__ == "__main__":
    main()
