import numpy as np
import pytest

pywt = pytest.importorskip("pywt")
torch = pytest.importorskip("torch")

from dreamer_dwt_fixed.config import BAND_CHOICES, N_CHANNELS, TARGET_FULLBAND_LENGTH
from dreamer_dwt_fixed.dataset import TrialOversampleChannelSampler
from dreamer_dwt_fixed.model import build_model
from dreamer_dwt_fixed.preprocessing import PreprocessConfig, preprocess_record
from dreamer_dwt_fixed.training import majority_vote_channels
from dreamer_dwt_fixed.train_loso import parse_fold


def test_preprocessing_interpolates_complete_record_without_segmentation():
    rng = np.random.default_rng(42)
    length = 257
    time = np.arange(length) / 128.0
    eeg = np.sin(2 * np.pi * 10.0 * time)[:, None] + 0.05 * rng.standard_normal((length, N_CHANNELS))
    values = preprocess_record(eeg, PreprocessConfig())
    assert set(values) == set(BAND_CHOICES)
    assert values["fullband"].shape == (N_CHANNELS, TARGET_FULLBAND_LENGTH)
    assert values["cA4"].shape[1] == values["cD4"].shape[1]
    assert values["cA4"].shape[1] < values["cD1"].shape[1] < TARGET_FULLBAND_LENGTH
    assert all(np.isfinite(array).all() for array in values.values())


@pytest.mark.parametrize("model_name", ["baseline", "vqc"])
def test_original_models_accept_batch_128(model_name):
    model = build_model(model_name, dropout=0.15)
    x = torch.randn(128, 1, 128)
    logits = model(x)
    assert logits.shape == (128, 2)
    logits.mean().backward()


class _DummyDataset:
    n_records = 4
    labels_by_record = np.asarray([0, 0, 0, 1])

    @staticmethod
    def trial_class_counts():
        return {0: 3, 1: 1}


def test_trial_oversampling_keeps_complete_channel_groups():
    sampler = TrialOversampleChannelSampler(_DummyDataset(), 42)
    indices = list(sampler)
    assert len(indices) == 6 * N_CHANNELS
    assert all(0 <= index < 4 * N_CHANNELS for index in indices)


def test_channel_vote():
    rows = [
        {"subject": "S01", "trial": 1, "score": 4, "true": 1, "pred": int(c >= 6), "p1": 0.8}
        for c in range(N_CHANNELS)
    ]
    result = majority_vote_channels(rows)
    assert result[0]["votes_1"] == 8
    assert result[0]["pred"] == 1


def test_loso_fold_parser():
    assert parse_fold("S01") == [0]
    assert parse_fold("23") == [22]
    assert len(parse_fold("all")) == 23
