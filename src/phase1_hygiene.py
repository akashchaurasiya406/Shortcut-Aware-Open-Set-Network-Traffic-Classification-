"""Phase 1 - Data hygiene.

Steps
 1. Drop exact duplicate rows.
 2. Drop flows with impossible timestamps (before 2020).
 3. Detect the time unit of every row (seconds vs microseconds) using the
    identity  Flow Packets/s * Flow Duration[s] = total packets,
    and convert all duration columns to seconds.
 4. Flag broken Idle/Active values (larger than the flow itself).
 5. Recompute rate columns from cleaned values; fix NaN/inf.
 6. Drop constant columns.
 7. Add meta_ columns (host, day, unit) used later as confounders, never as features.

Output: data/processed/clean.pkl and results/phase1/
"""
import numpy as np
import pandas as pd

from common import CLEAN, LABEL, RAW, RATE_COLS, TIME_COLS, Logger, results_dir

OUT = results_dir("phase1")
log = Logger()


def detect_unit(df: pd.DataFrame) -> pd.Series:
    """Return 'us' or 's' per row; fall back to the class majority."""
    n = df["Total Fwd Packet"] + df["Total Bwd packets"]
    implied = df["Flow Packets/s"] * df["Flow Duration"] / n   # 1 if seconds, 1e6 if us
    unit = pd.Series(pd.NA, index=df.index, dtype="object")
    ok = np.isfinite(implied) & (implied > 0)
    lr = np.log10(implied.where(ok))
    unit[ok & (lr.abs() < 1)] = "s"
    unit[ok & ((lr - 6).abs() < 1)] = "us"
    # rows we cannot decide (zero duration, single packet...) use the class majority
    majority = unit.groupby(df[LABEL]).agg(lambda s: s.dropna().mode().iat[0] if s.notna().any() else "s")
    unit = unit.fillna(df[LABEL].map(majority))
    return unit


def main():
    df = pd.read_csv(RAW, low_memory=False)
    df.columns = df.columns.str.strip()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], format="mixed")
    log(f"Loaded {len(df):,} rows")
    steps = [("raw", len(df))]

    # 1. duplicates
    df = df.drop_duplicates()
    steps.append(("after dropping exact duplicates", len(df)))

    # 2. impossible timestamps
    bad_ts = df["Timestamp"] < "2020-01-01"
    log(f"Dropping {bad_ts.sum()} rows with timestamps before 2020:",
        df.loc[bad_ts, LABEL].value_counts().to_dict())
    df = df[~bad_ts]
    steps.append(("after dropping pre-2020 timestamps", len(df)))

    # 3. units
    df["meta_unit"] = detect_unit(df)
    tab = pd.crosstab(df[LABEL], df["meta_unit"])
    tab.to_csv(OUT / "unit_by_class.csv")
    log("\nDetected time unit per class (rows):\n" + tab.to_string())
    us = df["meta_unit"] == "us"
    df[TIME_COLS] = df[TIME_COLS].astype(float)
    df.loc[us, TIME_COLS] = df.loc[us, TIME_COLS] / 1e6

    # 4. Idle/Active larger than the flow are impossible -> set to 0, flag them
    broken = (df[["Idle Max", "Active Max"]].max(axis=1) > df["Flow Duration"] * 1.01 + 1e-6)
    log(f"\nRows with Idle/Active > Flow Duration (set to 0): {broken.sum():,}",
        df.loc[broken, LABEL].value_counts().to_dict())
    idle_active = [c for c in TIME_COLS if c.startswith(("Idle", "Active"))]
    df.loc[broken, idle_active] = 0
    df["meta_idle_broken"] = broken

    # 5. recompute rates in a single unit
    dur = df["Flow Duration"].replace(0, np.nan)
    n_f, n_b = df["Total Fwd Packet"], df["Total Bwd packets"]
    byts = df["Total Length of Fwd Packet"] + df["Total Length of Bwd Packet"]
    df["Flow Bytes/s"] = byts / dur
    df["Flow Packets/s"] = (n_f + n_b) / dur
    df["Fwd Packets/s"] = n_f / dur
    df["Bwd Packets/s"] = n_b / dur
    df[RATE_COLS] = df[RATE_COLS].replace([np.inf, -np.inf], np.nan).fillna(0)

    # 6. constant columns
    const = [c for c in df.select_dtypes("number").columns if df[c].nunique() <= 1]
    df = df.drop(columns=const)
    log(f"\nDropped constant columns: {const}")

    # 7. confounder meta columns
    df["meta_host"] = df["Src IP"]
    df["meta_day"] = df["Timestamp"].dt.strftime("%Y-%m-%d")

    log("\nRow counts per step:")
    for name, n in steps:
        log(f"  {name:40s} {n:,}")
    log(f"\nFinal rows per class:\n{df[LABEL].value_counts().to_string()}")

    med = df.groupby(LABEL)["Flow Duration"].median()
    log(f"\nMedian Flow Duration in seconds after cleaning:\n{med.round(4).to_string()}")

    df.to_pickle(CLEAN)
    log(f"\nSaved {CLEAN}  ({len(df):,} rows, {df.shape[1]} columns)")
    log.save(OUT / "phase1_report.txt")


if __name__ == "__main__":
    main()
