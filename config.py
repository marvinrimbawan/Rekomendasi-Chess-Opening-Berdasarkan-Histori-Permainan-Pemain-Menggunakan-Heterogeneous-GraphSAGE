import random
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "raw" / "games.csv"
ARTIFACT_DIR = ROOT / "artifacts"
RESULT_DIR = ROOT / "results"
FIG_DIR = RESULT_DIR / "figures"

CFG = {
    "seed": 42,
    "min_ply": 4,
    "train_ratio": 0.80,
    "val_ratio": 0.10,
    "min_wins_positive": 1,
    "hidden_dim": 64,
    "dropout": 0.2,
    "lr": 3e-3,
    "weight_decay": 1e-4,
    "epochs": 80,
    "num_neg": 4,
    "mp_ratio": 0.70,
    "eval_every": 10,
    "top_k": 5,
}

SEED = CFG["seed"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_dirs():
    for d in (ARTIFACT_DIR, RESULT_DIR, FIG_DIR, DATA_PATH.parent):
        d.mkdir(parents=True, exist_ok=True)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)