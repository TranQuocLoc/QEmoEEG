from pathlib import Path


PROJECT_ROOT = Path("/home/sparc/workdir/sonnguyen/EEGMotion")
DEFAULT_MAT_FILE = PROJECT_ROOT / "data" / "DREAMER.mat"
DEFAULT_CACHE_DIR = PROJECT_ROOT / ".cache" / "dreamer_dwt_fixed_38240_sym6_l4_no_ica"
DEFAULT_RESULTS_ROOT = PROJECT_ROOT / "results" / "dreamer_dwt_fixed_38240_sym6_l4_channel_vote"

N_SUBJECTS = 23
N_TRIALS = 18
N_CHANNELS = 14
SAMPLING_RATE = 128
# Closest lower multiple of 16 to the original GAMEEMO length 38,252.
# This guarantees exact dyadic DWT lengths at level 4.
TARGET_FULLBAND_LENGTH = 38240

ELECTRODES = (
    "AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
    "O2", "P8", "T8", "FC6", "F4", "F8", "AF4",
)

DWT_FEATURES = ("cA4", "cD4", "cD3", "cD2", "cD1")
BAND_CHOICES = (*DWT_FEATURES, "fullband")
DWT_NOMINAL_BANDS_HZ = {
    "cA4": (0.0, 4.0),
    "cD4": (4.0, 8.0),
    "cD3": (8.0, 16.0),
    "cD2": (16.0, 32.0),
    "cD1": (32.0, 64.0),
}
DWT_BAND_NAMES = {
    "cA4": "delta",
    "cD4": "theta",
    "cD3": "alpha",
    "cD2": "beta",
    "cD1": "gamma",
}

TASK_TO_SCORE = {
    "arousal": "ScoreArousal",
    "valence": "ScoreValence",
}


def subject_name(index_zero_based: int) -> str:
    return f"S{index_zero_based + 1:02d}"
