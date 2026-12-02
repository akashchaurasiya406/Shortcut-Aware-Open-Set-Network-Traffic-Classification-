"""Option (b): side-by-side comparison of results WITH and WITHOUT the 'other' class.

Reads the result CSVs of both variants and writes
results/comparison/with_vs_without_other.txt (+ one CSV per table).
Run after:  run_variants.ps1
"""
import pandas as pd

from common import RESULTS, Logger

OUT = RESULTS / "comparison"
OUT.mkdir(exist_ok=True)
log = Logger()
V = {"with other": "", "without other": "_no_other"}


def read(phase, file):
    out = {}
    for name, suf in V.items():
        p = RESULTS / f"{phase}{suf}" / file
        if p.exists():
            out[name] = pd.read_csv(p)
    return out


def side_by_side(title, frames, index, value, columns=None, fname=None):
    parts = []
    for name, df in frames.items():
        t = df.pivot_table(index=index, columns=columns, values=value) if columns else df.groupby(index)[[value]].mean()
        t.columns = pd.MultiIndex.from_product([[name], [str(c) for c in t.columns]])
        parts.append(t)
    if not parts:
        log(f"\n{title}: (missing)")
        return
    t = pd.concat(parts, axis=1)
    t.round(3).to_csv(OUT / f"{fname}.csv")
    log(f"\n{title}\n" + t.round(3).to_string())


def main():
    log("RESULTS WITH vs WITHOUT the 'other' class (option b)")
    log("Metric: mean per-class recall unless stated. Higher is better.")

    side_by_side("Phase 2 - Random Forest, random 70/30 split (macro-F1)",
                 read("phase2", "rf_ablation.csv"), "setting", "macro_f1", fname="phase2_rf")

    p3 = read("phase3", "recall_by_split.csv")
    p3 = {k: v.rename(columns={"Unnamed: 0": "class"}).melt("class", var_name="split", value_name="recall")
          for k, v in p3.items()}
    side_by_side("Phase 3 - Random Forest recall per class and split", p3, "class", "recall",
                 columns="split", fname="phase3_recall")

    side_by_side("Phase 3b - cross-dataset (mean recall)", read("phase3b", "cross_dataset_results.csv"),
                 ["features", "model"], "mean_recall", columns="direction", fname="phase3b_cross")
    cd = read("phase3b", "cross_dataset_results.csv")
    cd = {k: v[v.direction == "ours->Darknet"].melt(["direction", "features", "model", "mean_recall"],
                                                     var_name="class", value_name="recall").dropna()
          for k, v in cd.items()}
    side_by_side("Phase 3b - ours -> Darknet recall per class", cd, ["features", "model"], "recall",
                 columns="class", fname="phase3b_darknet_classes")
    side_by_side("Phase 3b - open-set, Darknet Tor as unknown (AUROC)", read("phase3b", "openset_tor.csv"),
                 ["features", "method"], "auroc_tor_vs_known", fname="phase3b_tor")

    side_by_side("Phase 6 - models x feature sets x splits", read("phase6", "summary.csv"),
                 ["features", "model"], "unseen_host", fname="phase6_unseen_host")
    side_by_side("Phase 6 - worst environment split", read("phase6", "summary.csv"),
                 ["features", "model"], "worst_env_split", fname="phase6_worst")

    side_by_side("Phase 7 - open-set AUROC (mean over held-out classes)", read("phase7_8", "openset_results.csv"),
                 ["features", "method"], "auroc", fname="phase7_auroc")
    side_by_side("Phase 8 - incremental: recall on the NEW class", read("phase7_8", "incremental_results.csv"),
                 ["features", "method", "k"], "new_recall", fname="phase8_new")

    log.save(OUT / "with_vs_without_other.txt")


if __name__ == "__main__":
    main()
