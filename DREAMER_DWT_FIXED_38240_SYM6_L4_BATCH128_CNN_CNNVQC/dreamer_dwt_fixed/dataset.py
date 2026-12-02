from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .cache import INDEX_FILE, RECORD_FILE, load_cache_manifest, record_group
from .config import BAND_CHOICES, N_CHANNELS, TASK_TO_SCORE


class DreamerFullRecordChannelDataset(Dataset):
    """One item is one complete, interpolated EEG channel of one DREAMER trial."""

    def __init__(self, cache_dir: Path, subject_indices: Iterable[int], task: str, band: str) -> None:
        if task not in TASK_TO_SCORE:
            raise ValueError(f"task must be one of {sorted(TASK_TO_SCORE)}")
        if band not in BAND_CHOICES:
            raise ValueError(f"band must be one of {BAND_CHOICES}")
        self.cache_dir = Path(cache_dir)
        self.manifest = load_cache_manifest(self.cache_dir)
        self.h5_path = self.cache_dir / RECORD_FILE
        index = np.load(self.cache_dir / INDEX_FILE)
        self.subject_idx = index["subject_idx"]
        self.trial_idx = index["trial_idx"]
        self.scores = index[task]
        self.lengths = index[f"length_{band}"]
        requested = np.asarray(sorted(set(int(i) for i in subject_indices)), dtype=np.int16)
        if requested.size == 0:
            raise ValueError("subject_indices cannot be empty")
        self.record_indices = np.flatnonzero(np.isin(self.subject_idx, requested))
        self.labels_by_record = (self.scores[self.record_indices] >= 3).astype(np.int64)
        self.task = task
        self.band = band
        self._h5: h5py.File | None = None

    def _file(self) -> h5py.File:
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, "r")
        return self._h5

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_h5"] = None
        return state

    def close(self) -> None:
        if getattr(self, "_h5", None) is not None:
            self._h5.close()
            self._h5 = None

    def __del__(self):
        self.close()

    @property
    def n_records(self) -> int:
        return int(self.record_indices.size)

    def __len__(self) -> int:
        return self.n_records * N_CHANNELS

    def __getitem__(self, item: int):
        record_position, channel_idx = divmod(int(item), N_CHANNELS)
        record_idx = int(self.record_indices[record_position])
        x = np.asarray(self._file()[f"{record_group(record_idx)}/{self.band}"][channel_idx], dtype=np.float32)
        x = np.ascontiguousarray(x[None, :])
        score = int(self.scores[record_idx])
        meta = {
            "record_idx": record_idx,
            "subject_idx": int(self.subject_idx[record_idx]),
            "trial_idx": int(self.trial_idx[record_idx]),
            "channel_idx": channel_idx,
            "score": score,
            "valid_length": int(self.lengths[record_idx]),
        }
        return torch.from_numpy(x), torch.tensor(int(score >= 3), dtype=torch.long), meta

    def trial_class_counts(self) -> dict[int, int]:
        count = np.bincount(self.labels_by_record, minlength=2)
        return {0: int(count[0]), 1: int(count[1])}


class TrialOversampleChannelSampler(Sampler[int]):
    """Oversample minority trials, then yield every one of their 14 channels."""

    def __init__(self, dataset: DreamerFullRecordChannelDataset, seed: int) -> None:
        self.dataset = dataset
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _record_positions(self) -> np.ndarray:
        labels = self.dataset.labels_by_record
        by_class = [np.flatnonzero(labels == label) for label in (0, 1)]
        if not all(values.size for values in by_class):
            raise ValueError("Cannot oversample a fold with a missing class")
        target = max(values.size for values in by_class)
        rng = np.random.default_rng(self.seed + self.epoch)
        balanced = []
        for values in by_class:
            if values.size < target:
                values = np.concatenate((values, rng.choice(values, target - values.size, replace=True)))
            balanced.append(values)
        positions = np.concatenate(balanced)
        rng.shuffle(positions)
        return positions

    def __iter__(self) -> Iterator[int]:
        positions = self._record_positions()
        indices = np.concatenate(
            [np.arange(position * N_CHANNELS, (position + 1) * N_CHANNELS) for position in positions]
        )
        rng = np.random.default_rng(self.seed + self.epoch + 10_000)
        rng.shuffle(indices)
        return iter(indices.tolist())

    def __len__(self) -> int:
        counts = self.dataset.trial_class_counts()
        return 2 * max(counts.values()) * N_CHANNELS
