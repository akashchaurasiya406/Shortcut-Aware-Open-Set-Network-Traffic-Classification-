"""Phase 3c - Why does every Darknet flow get classified as 'other'?

Hypothesis: our 'other' class was extracted with the same tool (CICFlowMeter-V3)
as Darknet2020, while the other five classes used a newer extractor. The model then
learns "old extractor -> other" instead of protocol behaviour.

Evidence collected here:
 1. Share of rows whose raw Idle Max > Flow Duration (a V3 bug) per source.
 2. Timestamp format per source.
 3. Ours -> Darknet again, with the 'other' class removed from training.

Output: results/phase3b/extractor_diagnostic.txt
"""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from common import LABEL, RAW, SEED, Logger, feature_cols, load_clean, results_dir
from external import DARKNET, load_darknet
from features import feature_sets

OUT = results_dir("phase3b")
log = Logger()


def main():
    raw = pd.read_csv(RAW, usecols=[LABEL, "Idle Max", "Flow Duration", "Timestamp"])
    rd = pd.read_csv(DARKNET, usecols=["Idle Max", "Flow Duration", "Timestamp"])
    bug = (raw["Idle Max"] > raw["Flow Duration"]).groupby(raw[LABEL]).mean()
    log("1. Share of rows with Idle Max > Flow Duration (CICFlowMeter-V3 bug):")
    log("   ours: " + str(bug.round(3).to_dict()))
    log(f"   Darknet2020: {(rd['Idle Max'] > rd['Flow Duration']).mean():.3f}")
    log("\n2. Timestamp format examples:")
    for cls in ["DNS", "other"]:
        log(f"   ours {cls:6s}: {raw.loc[raw[LABEL] == cls, 'Timestamp'].iloc[0]}")
    log(f"   Darknet2020: {rd['Timestamp'].iloc[0]}")

    ours, dk = load_clean(), load_darknet()
    known = dk[dk[LABEL] != "Tor"]
    fo, fd = feature_sets(ours, feature_cols(ours)), feature_sets(dk, feature_cols(ours))
    log("\n3. Ours -> Darknet with 'other' REMOVED from training (row = true, column = predicted):")
    for name in ["cleaned - init window", "invariant"]:
        m = ours[LABEL] != "other"
        rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED,
                                    class_weight="balanced_subsample").fit(fo[name][m], ours.loc[m, LABEL])
        p = pd.Series(rf.predict(fd[name].loc[known.index]), index=known.index)
        log(f"\n   {name}:\n" + pd.crosstab(known[LABEL], p, normalize="index").round(3).to_string())
    log.save(OUT / "extractor_diagnostic.txt")


if __name__ == "__main__":
    main()
