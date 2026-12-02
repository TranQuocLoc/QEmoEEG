#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .cache import load_cache_manifest
from .config import BAND_CHOICES, DEFAULT_CACHE_DIR, DEFAULT_RESULTS_ROOT, N_SUBJECTS, subject_name
from .dataset import DreamerFullRecordChannelDataset, TrialOversampleChannelSampler
from .metrics import binary_metrics, mean_std_metrics
from .model import build_model
from .training import fold_is_complete, train_and_test_fold, write_json
from .utils import seed_everything, seed_worker, trainable_parameters


def parse_fold(value: str) -> list[int]:
    if value.lower() == "all":
        return list(range(N_SUBJECTS))
    number = int(value[1:]) if value.upper().startswith("S") else int(value)
    if not 1 <= number <= N_SUBJECTS:
        raise ValueError(f"fold must be all, S01..S{N_SUBJECTS:02d}, or 1..{N_SUBJECTS}")
    return [number - 1]


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def aggregate_completed_folds(run_dir: Path) -> dict | None:
    levels = ("channel", "trial_vote")
    values = {level: {"true": [], "pred": [], "p1": []} for level in levels}
    fold_metrics = {level: [] for level in levels}
    folds = []
    for fold_dir in sorted(run_dir.glob("fold_S*")):
        metric_path = fold_dir / "metrics.json"
        paths = {
            "channel": fold_dir / "channel_predictions.csv",
            "trial_vote": fold_dir / "trial_vote_predictions.csv",
        }
        if not metric_path.is_file() or not all(path.is_file() for path in paths.values()):
            continue
        metric = json.loads(metric_path.read_text(encoding="utf-8"))
        if metric.get("status") != "complete":
            continue
        for level in levels:
            for row in read_csv(paths[level]):
                values[level]["true"].append(int(row["true"]))
                values[level]["pred"].append(int(row["pred"]))
                values[level]["p1"].append(float(row["p1"]))
            fold_metrics[level].append(metric[level])
        folds.append(fold_dir.name.removeprefix("fold_"))
    if not folds:
        return None
    result = {
        "completed_folds": folds,
        "n_completed_folds": len(folds),
        "micro_over_all_predictions": {
            level: binary_metrics(values[level]["true"], values[level]["pred"], values[level]["p1"])
            for level in levels
        },
        "macro_mean_std_over_folds": {
            level: mean_std_metrics(fold_metrics[level]) for level in levels
        },
    }
    write_json(result, run_dir / "aggregate_metrics.json")
    return result


def parse_args():
    parser = argparse.ArgumentParser(
        description="DREAMER fixed-length interpolated full-record channel-vote LOSO"
    )
    parser.add_argument("--model", choices=["baseline", "vqc", "all"], default="all")
    parser.add_argument("--task", choices=["arousal", "valence", "all"], default="all")
    parser.add_argument("--band", choices=[*BAND_CHOICES, "all"], default="fullband")
    parser.add_argument("--fold", default="all")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--grad-accum-batches", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--balance-mode", choices=["none", "trial_oversample"], default="none")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--skip-completed", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--log-every", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.grad_accum_batches < 1:
        raise ValueError("epochs, batch-size, and grad-accum-batches must be positive")
    folds = parse_fold(args.fold)
    models = ["baseline", "vqc"] if args.model == "all" else [args.model]
    tasks = ["arousal", "valence"] if args.task == "all" else [args.task]
    bands = list(BAND_CHOICES) if args.band == "all" else [args.band]
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    cache_manifest = load_cache_manifest(args.cache_dir)
    cache_identity = {
        "source_size_bytes": cache_manifest.get("source_size_bytes"),
        "preprocessing": cache_manifest.get("preprocessing"),
        "record_policy": cache_manifest.get("record_policy"),
        "length_ranges": cache_manifest.get("length_ranges"),
        "storage_dtype": cache_manifest.get("storage_dtype"),
        "total_records": cache_manifest.get("total_records"),
    }

    for model_name in models:
        for band in bands:
            for task in tasks:
                run_dir = args.results_root / model_name / band / task / f"seed_{args.seed}"
                run_dir.mkdir(parents=True, exist_ok=True)
                probe = build_model(model_name, args.dropout)
                length_range = cache_manifest["length_ranges"][band]
                run_config = {
                    **vars(args),
                    "cache_dir": str(args.cache_dir),
                    "results_root": str(args.results_root),
                    "model": model_name,
                    "band": band,
                    "task": task,
                    "parameters": trainable_parameters(probe),
                    "input": f"fixed-length channel batches [B,1,T], T={length_range[0]}, B={args.batch_size}",
                    "label_rule": "score >= 3 -> class 1; score < 3 -> class 0",
                    "record_policy": cache_manifest["record_policy"],
                    "vote": "majority vote over exactly 14 full-channel predictions per trial",
                    "tie_policy": "class 0, matching np.argmax in the original RAR",
                    "resume_policy": "skip complete folds; resume incomplete fold from last epoch checkpoint",
                }
                write_json(run_config, run_dir / "config.json")
                print(
                    f"model={model_name} band={band} task={task} device={device} "
                    f"input=[B,1,T] B={args.batch_size} T={length_range[0]} "
                    f"params={run_config['parameters']:,} epochs={args.epochs} balance={args.balance_mode}"
                )
                del probe

                for test_subject_idx in folds:
                    test_subject = subject_name(test_subject_idx)
                    fold_dir = run_dir / f"fold_{test_subject}"
                    signature = {
                        "model": model_name,
                        "model_input_channels": 1,
                        "band": band,
                        "task": task,
                        "test_subject": test_subject,
                        "cache_dir": str(args.cache_dir.resolve()),
                        "lr": args.lr,
                        "weight_decay": args.weight_decay,
                        "grad_clip": args.grad_clip,
                        "batch_size": args.batch_size,
                        "grad_accum_batches": args.grad_accum_batches,
                        "dropout": args.dropout,
                        "balance_mode": args.balance_mode,
                        "seed": args.seed,
                        "amp": args.amp,
                        "cache_identity": cache_identity,
                    }
                    if args.skip_completed and fold_is_complete(fold_dir, args.epochs, signature):
                        print(f"SKIP complete: {model_name}/{band}/{task}/{test_subject}")
                        continue

                    fold_seed = args.seed + test_subject_idx
                    seed_everything(fold_seed, deterministic=args.deterministic)
                    train_subjects = [i for i in range(N_SUBJECTS) if i != test_subject_idx]
                    train_ds = DreamerFullRecordChannelDataset(
                        args.cache_dir, train_subjects, task, band
                    )
                    test_ds = DreamerFullRecordChannelDataset(
                        args.cache_dir, [test_subject_idx], task, band
                    )
                    train_sampler = (
                        TrialOversampleChannelSampler(train_ds, fold_seed)
                        if args.balance_mode == "trial_oversample"
                        else None
                    )
                    train_before = train_ds.trial_class_counts()
                    if args.balance_mode == "trial_oversample":
                        target = max(train_before.values())
                        train_effective = {0: target, 1: target}
                    else:
                        train_effective = train_before
                    balance_report = {
                        "mode": args.balance_mode,
                        "unit": "whole trial oversampled before its 14 full-record channels are batched",
                        "before_trial_counts": train_before,
                        "effective_trial_counts_per_epoch": train_effective,
                        "smote": "not used; class balancing is group-aware trial oversampling",
                    }
                    print("=" * 88)
                    print(
                        f"{model_name.upper()} | {band} | {task.upper()} | "
                        f"LOSO {test_subject_idx + 1:02d}/{N_SUBJECTS}: test={test_subject}"
                    )
                    print(
                        f"train trials={train_ds.n_records} classes={train_before} "
                        f"effective={train_effective}; train channels={len(train_ds)} | "
                        f"test trials={test_ds.n_records} channels={len(test_ds)} "
                        f"classes={test_ds.trial_class_counts()}"
                    )
                    common = {
                        "num_workers": args.num_workers,
                        "pin_memory": device.type == "cuda",
                        "persistent_workers": args.num_workers > 0,
                        "worker_init_fn": seed_worker,
                    }
                    train_loader = DataLoader(
                        train_ds,
                        batch_size=args.batch_size,
                        shuffle=train_sampler is None,
                        sampler=train_sampler,
                        drop_last=False,
                        **common,
                    )
                    test_loader = DataLoader(
                        test_ds,
                        batch_size=args.batch_size,
                        shuffle=False,
                        drop_last=False,
                        **common,
                    )
                    model = build_model(model_name, args.dropout)
                    metrics = train_and_test_fold(
                        model,
                        train_loader,
                        test_loader,
                        device,
                        fold_dir,
                        args.epochs,
                        args.lr,
                        args.weight_decay,
                        args.grad_clip,
                        args.grad_accum_batches,
                        args.amp,
                        signature,
                        args.resume,
                        args.log_every,
                        balance_report,
                    )
                    print(
                        f"{test_subject}: channel_ACC={metrics['channel']['accuracy']:.4f}; "
                        f"trial_vote_ACC={metrics['trial_vote']['accuracy']:.4f}"
                    )
                    train_ds.close()
                    test_ds.close()
                    del model, train_loader, test_loader, train_sampler, train_ds, test_ds
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                aggregate = aggregate_completed_folds(run_dir)
                if aggregate is not None:
                    trial = aggregate["micro_over_all_predictions"]["trial_vote"]
                    print(
                        f"Aggregate {model_name}/{band}/{task}: "
                        f"folds={aggregate['n_completed_folds']} "
                        f"trial_vote_ACC={trial['accuracy']:.4f} "
                        f"trial_vote_F1={trial['f1_macro']:.4f}"
                    )


if __name__ == "__main__":
    main()
