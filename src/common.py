"""Shared paths, column groups and helpers for all phases."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "Dataset.csv"
CLEAN = ROOT / "data" / "processed" / "clean.pkl"
RESULTS = ROOT / "results"
SEED = 42

ID_COLS = ["Src IP", "Dst IP", "Src Port", "Dst Port", "Protocol", "Timestamp"]
LABEL = "Label"

# All columns whose values are durations (seconds after cleaning).
TIME_COLS = [
    "Flow Duration",
    "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
    "Active Mean", "Active Std", "Active Max", "Active Min",
    "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
]
# Rate columns (per second) - depend on the duration unit.
RATE_COLS = ["Flow Bytes/s", "Flow Packets/s", "Fwd Packets/s", "Bwd Packets/s"]


# Option (b): every phase can run with or without the 'other' class.
#   set THESIS_VARIANT=no_other  -> 'other' is dropped, results go to results/<phase>_no_other/
#   unset / "all"                -> all six classes, results go to results/<phase>/
import os

VARIANT = os.environ.get("THESIS_VARIANT", "all")
EXCLUDED = {"all": [], "no_other": ["other"]}[VARIANT]


def results_dir(name: str) -> Path:
    d = RESULTS / (name if VARIANT == "all" else f"{name}_{VARIANT}")
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_clean() -> pd.DataFrame:
    df = pd.read_pickle(CLEAN)
    if EXCLUDED:
        df = df[~df[LABEL].isin(EXCLUDED)].copy()
        df[LABEL] = df[LABEL].astype(str)
    return df


def feature_cols(df: pd.DataFrame, drop=()) -> list[str]:
    """Numeric flow features: no identifiers, label or helper columns."""
    skip = set(ID_COLS) | {LABEL} | set(drop)
    return [c for c in df.columns
            if c not in skip and not c.startswith("meta_")
            and pd.api.types.is_numeric_dtype(df[c])]


class Logger:
    """Print and keep lines so each phase can save a text report."""

    def __init__(self):
        self.lines = []

    def __call__(self, *parts):
        s = " ".join(str(p) for p in parts)
        print(s)
        self.lines.append(s)

    def save(self, path: Path):
        path.write_text("\n".join(self.lines), encoding="utf-8")


def macro_f1(y_true, y_pred) -> float:
    from sklearn.metrics import f1_score
    return f1_score(y_true, y_pred, average="macro")


def finite(X: pd.DataFrame) -> pd.DataFrame:
    return X.replace([np.inf, -np.inf], np.nan).fillna(0)
