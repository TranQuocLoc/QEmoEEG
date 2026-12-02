from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat
from torch.utils.data import Dataset

from .config import (
    GAME_TO_LABEL,
    GAMES,
    N_CHANNELS,
    SUBJECTS,
    TARGET_LENGTH,
)


SUBJECT_RE = re.compile(r"S(\d{1,2})", re.IGNORECASE)
GAME_RE = re.compile(r"G([1-4])", re.IGNORECASE)


@dataclass(frozen=True)
class Record:
    subject: str
    game: str
    path: Path

    @property
    def label(self) -> int:
        return GAME_TO_LABEL[self.game]


def resolve_gameemo_root(root: Path) -> Path:
    """Find the directory that directly contains S01..S28.

    Kaggle archives sometimes unpack as GAMEEMO/GAMEEMO/... .
    """
    root = Path(root).expanduser().resolve()
    candidates = [root]
    candidates.extend(p for p in root.rglob("*") if p.is_dir() and p.name.upper() == "GAMEEMO")
    for c in candidates:
        if (c / "S01").is_dir() and (c / "S28").is_dir():
            return c
    # More tolerant fallback: a directory with at least 20 Sxx children.
    for c in [root, *[p for p in root.rglob("*") if p.is_dir()]]:
        kids = {p.name.upper() for p in c.iterdir() if p.is_dir()} if c.exists() else set()
        if sum(s in kids for s in SUBJECTS) >= 20:
            return c
    raise FileNotFoundError(
        f"Could not locate GAMEEMO subject folders under {root}. "
        "Expected a directory containing S01 ... S28."
    )


def _is_preprocessed_path(path: Path) -> bool:
    s = str(path).lower()
    return "preprocess" in s or "preproceed" in s


def discover_records(root: Path, prefer_csv: bool = True) -> list[Record]:
    root = resolve_gameemo_root(root)
    selected: dict[tuple[str, str], Path] = {}

    files = list(root.rglob("*.csv")) + list(root.rglob("*.mat"))
    # Prefer preprocessed data. Ignore SAM/gameplay and obvious raw directories.
    files = [p for p in files if _is_preprocessed_path(p)]
    if not files:
        raise FileNotFoundError(f"No preprocessed .csv/.mat files found under {root}")

    def rank(p: Path) -> tuple[int, int, int]:
        # lower is better: csv (if requested), 'AllChannels', shorter path
        ext_rank = 0 if (prefer_csv and p.suffix.lower() == ".csv") else 1
        if not prefer_csv:
            ext_rank = 0 if p.suffix.lower() == ".mat" else 1
        allch_rank = 0 if "allchannels" in p.name.lower().replace("_", "") else 1
        return ext_rank, allch_rank, len(str(p))

    for p in sorted(files, key=rank):
        whole = " ".join([p.name, *[x.name for x in p.parents]])
        sm = SUBJECT_RE.search(whole)
        gm = GAME_RE.search(p.name)
        if sm is None or gm is None:
            continue
        subject = f"S{int(sm.group(1)):02d}"
        game = f"G{int(gm.group(1))}"
        if subject not in SUBJECTS or game not in GAMES:
            continue
        selected.setdefault((subject, game), p)

    missing = [(s, g) for s in SUBJECTS for g in GAMES if (s, g) not in selected]
    if missing:
        preview = ", ".join(f"{s}-{g}" for s, g in missing[:12])
        raise FileNotFoundError(
            f"Expected 112 subject/game recordings, found {len(selected)}. "
            f"Missing examples: {preview}. Run scripts/inspect_gameemo.py to inspect paths."
        )

    return [Record(s, g, selected[(s, g)]) for s in SUBJECTS for g in GAMES]


def _clean_numeric_frame(df: pd.DataFrame) -> np.ndarray:
    numeric = df.apply(pd.to_numeric, errors="coerce")
    # Drop rows/columns that are almost entirely metadata/non-numeric.
    numeric = numeric.loc[numeric.notna().mean(axis=1) > 0.50]
    numeric = numeric.loc[:, numeric.notna().mean(axis=0) > 0.50]
    arr = numeric.to_numpy(dtype=np.float64)
    if np.isnan(arr).any():
        # Fill sparse holes by column median, then zero as final fallback.
        col_med = np.nanmedian(arr, axis=0)
        inds = np.where(np.isnan(arr))
        arr[inds] = np.take(col_med, inds[1])
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def load_csv_signal(path: Path) -> np.ndarray:
    # sep=None lets pandas infer comma/semicolon/tab while remaining robust to Kaggle copies.
    try:
        df = pd.read_csv(path, header=None, sep=None, engine="python")
    except Exception:
        df = pd.read_csv(path, header=None)
    arr = _clean_numeric_frame(df)
    return _orient_channels(arr, source=str(path))


def load_mat_signal(path: Path) -> np.ndarray:
    mat = loadmat(path)
    candidates: list[np.ndarray] = []
    for k, v in mat.items():
        if k.startswith("__") or not isinstance(v, np.ndarray) or v.ndim != 2:
            continue
        if not np.issubdtype(v.dtype, np.number):
            continue
        if min(v.shape) >= 12 and max(v.shape) >= 1000:
            candidates.append(np.asarray(v, dtype=np.float64))
    if not candidates:
        raise ValueError(f"No suitable 2-D EEG array found in {path}")
    # Prefer arrays having an exact 14-channel dimension; otherwise largest numeric array.
    candidates.sort(key=lambda a: (0 if N_CHANNELS in a.shape else 1, -a.size))
    return _orient_channels(candidates[0], source=str(path))


def _orient_channels(arr: np.ndarray, source: str = "array") -> np.ndarray:
    """Return [14, time], tolerating a small metadata row/column."""
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D EEG array from {source}; got {arr.shape}")

    if arr.shape[0] == N_CHANNELS:
        out = arr
    elif arr.shape[1] == N_CHANNELS:
        out = arr.T
    else:
        # Tolerate one/two numeric metadata rows or columns.
        # EEG time dimension should be much larger than channel dimension.
        if arr.shape[0] > 1000 and 14 < arr.shape[1] <= 18:
            # Metadata is typically at the beginning (index/time). Take the last 14 columns.
            out = arr[:, -N_CHANNELS:].T
        elif arr.shape[1] > 1000 and 14 < arr.shape[0] <= 18:
            out = arr[-N_CHANNELS:, :]
        else:
            raise ValueError(
                f"Cannot infer 14 EEG channels from {source}; cleaned shape={arr.shape}. "
                "Inspect this file and adjust loader if your Kaggle copy differs."
            )

    if out.shape[1] < 1000:
        raise ValueError(f"Signal too short in {source}: {out.shape}")
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def load_record(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".csv":
        return load_csv_signal(path)
    if path.suffix.lower() == ".mat":
        return load_mat_signal(path)
    raise ValueError(f"Unsupported file: {path}")


def fit_length(x: np.ndarray, target_length: int = TARGET_LENGTH) -> np.ndarray:
    """Match the paper's 38,252 samples per channel without temporal segmentation."""
    if x.shape[-1] == target_length:
        return x
    if x.shape[-1] > target_length:
        return x[..., :target_length]
    pad = target_length - x.shape[-1]
    return np.pad(x, ((0, 0), (0, pad)), mode="edge")


def build_cache(
    root: Path,
    cache_path: Path,
    target_length: int = TARGET_LENGTH,
    prefer_csv: bool = True,
    force: bool = False,
) -> Path:
    """Create a float32 .npy cache shaped [28,4,14,38252]."""
    cache_path = Path(cache_path)
    meta_path = cache_path.with_suffix(".meta.npz")
    if cache_path.exists() and meta_path.exists() and not force:
        return cache_path

    records = discover_records(root, prefer_csv=prefer_csv)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.lib.format.open_memmap(
        cache_path,
        mode="w+",
        dtype=np.float32,
        shape=(len(SUBJECTS), len(GAMES), N_CHANNELS, target_length),
    )
    paths: list[str] = []
    for rec in records:
        si = SUBJECTS.index(rec.subject)
        gi = GAMES.index(rec.game)
        eeg = fit_length(load_record(rec.path), target_length)
        arr[si, gi] = eeg
        paths.append(str(rec.path))
        print(f"cached {rec.subject} {rec.game}: {rec.path.name} {tuple(eeg.shape)}")
    arr.flush()
    np.savez(
        meta_path,
        subjects=np.array(SUBJECTS),
        games=np.array(GAMES),
        paths=np.array(paths, dtype=object),
        target_length=np.array([target_length]),
    )
    return cache_path


class GameEmoChannelDataset(Dataset):
    """Channel-level samples matching the 2025 paper's evaluation unit.

    Each item is one complete 5-minute EEG channel from one game/trial.
    28 subjects x 4 trials x 14 channels = 1568 channel-level samples.
    """

    def __init__(
        self,
        cache_path: Path,
        subject_indices: Iterable[int],
        normalization: str = "zscore",
    ) -> None:
        self.cache_path = Path(cache_path)
        self.data = np.load(self.cache_path, mmap_mode="r")
        self.subject_indices = list(subject_indices)
        self.normalization = normalization
        self.items = [
            (si, gi, ci)
            for si in self.subject_indices
            for gi in range(len(GAMES))
            for ci in range(N_CHANNELS)
        ]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        si, gi, ci = self.items[idx]
        x = np.asarray(self.data[si, gi, ci], dtype=np.float32).copy()
        if self.normalization == "zscore":
            mean = float(x.mean())
            std = float(x.std())
            x = (x - mean) / max(std, 1e-6)
        elif self.normalization == "robust":
            med = float(np.median(x))
            q25, q75 = np.percentile(x, [25, 75])
            x = (x - med) / max(float(q75 - q25), 1e-6)
        elif self.normalization != "none":
            raise ValueError(f"Unknown normalization: {self.normalization}")

        # [1,T] because each channel is classified independently before channel voting.
        x_t = torch.from_numpy(x).unsqueeze(0)
        y = gi
        meta = {
            "subject_idx": si,
            "subject": SUBJECTS[si],
            "game_idx": gi,
            "game": GAMES[gi],
            "channel_idx": ci,
        }
        return x_t, y, meta
