"""Phase 0 - Dataset inventory and profiling.

Reads data/raw/Dataset.csv and reproduces the dataset facts used in the
thesis proposal (class sizes, source hosts, capture windows, Flow Duration
medians, duplicates, odd timestamps). Writes everything to results/phase0/.

Run from the Work folder:   python src/phase0_profile.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "Dataset.csv"
OUT = ROOT / "results" / "phase0"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    df = pd.read_csv(RAW, low_memory=False)
    df.columns = df.columns.str.strip()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce", format="mixed")

    lines = []
    log = lambda s="": (print(s), lines.append(str(s)))

    log(f"Rows: {len(df):,}   Columns: {df.shape[1]}")
    log(f"Protocol counts (6=TCP, 17=UDP):\n{df['Protocol'].value_counts().to_string()}")
    log(f"Unparseable timestamps: {df['Timestamp'].isna().sum():,}")

    # 1. Per-class summary table (proposal page 6)
    g = df.groupby("Label")
    summary = pd.DataFrame({
        "flows": g.size(),
        "source_hosts": g["Src IP"].nunique(),
        "main_src_host": g["Src IP"].agg(lambda s: s.value_counts().index[0]),
        "main_src_host_flows": g["Src IP"].agg(lambda s: s.value_counts().iloc[0]),
        "dst_ports": g["Dst Port"].nunique(),
        "top_dst_port": g["Dst Port"].agg(lambda s: s.value_counts().index[0]),
        "first_ts": g["Timestamp"].min(),
        "last_ts": g["Timestamp"].max(),
        "median_flow_duration": g["Flow Duration"].median(),
    }).sort_values("flows", ascending=False)
    summary.to_csv(OUT / "class_summary.csv")
    log("\nPer-class summary:\n" + summary.to_string())

    # 2. Duplicates
    dup = df.duplicated(keep="first")
    dup_by_class = df[dup]["Label"].value_counts()
    dup_by_class.to_csv(OUT / "duplicates_by_class.csv")
    log(f"\nExact duplicate rows: {dup.sum():,}\n{dup_by_class.to_string()}")

    # 3. Odd timestamps (before 2020)
    odd = df[df["Timestamp"] < "2020-01-01"]
    log(f"\nTimestamps before 2020: {len(odd):,}")
    if len(odd):
        log(odd.groupby("Label")["Timestamp"].agg(["count", "min", "max"]).to_string())

    # 4. Missing / infinite values
    num = df.select_dtypes("number")
    bad = (num.isna() | num.isin([float("inf"), float("-inf")])).sum()
    bad = bad[bad > 0]
    log(f"\nColumns with NaN/inf:\n{bad.to_string() if len(bad) else 'none'}")

    # 5. Constant columns (useless features)
    const = [c for c in num.columns if num[c].nunique() <= 1]
    log(f"\nConstant columns ({len(const)}): {const}")

    (OUT / "phase0_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()



