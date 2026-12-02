from pathlib import Path

DEFAULT_PROJECT_ROOT = Path("/home/sparc/workdir/sonnguyen/EEGMotion")
DEFAULT_DATA_ROOT = DEFAULT_PROJECT_ROOT / "GAMEEMO"
DEFAULT_RESULTS_ROOT = DEFAULT_PROJECT_ROOT / "results"

SUBJECTS = [f"S{i:02d}" for i in range(1, 29)]
GAMES = ["G1", "G2", "G3", "G4"]
LABEL_NAMES = ["boring", "calm", "horror", "funny"]
GAME_TO_LABEL = {g: i for i, g in enumerate(GAMES)}

N_SUBJECTS = 28
N_GAMES = 4
N_CHANNELS = 14
TARGET_LENGTH = 38252
SAMPLING_RATE = 128
