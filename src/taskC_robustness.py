"""Task C - Statistical robustness: are the key differences real or seed noise?

Repeats the headline experiments with 5 random seeds (model randomness + a 90%
bootstrap subsample of the training data) and reports mean +/- std:
  1. unseen-host recall (Random Forest), without 'other'
  2. ours -> Darknet2020 recall, with and without 'other'
for the feature sets 'cleaned - init window' and 'invariant'.
A paired comparison (same seed) between the two feature sets is also reported.

Output: results/taskC/
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score

from common import CLEAN, LABEL, Logger, RESULTS, feature_cols
from external import load_darknet
from features import feature_sets
from splits import unseen_host

OUT = RESULTS / "taskC"
OUT.mkdir(exist_ok=True)
log = Logger()
SEEDS = [0, 1, 2, 3, 4]
FSETS = ["cleaned - init window", "invariant"]


def fit(X, y, seed):
    idx = y.sample(frac=0.9, random_state=seed).index
    return RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed,
                                  class_weight="balanced_subsample").fit(X.loc[idx], y.loc[idx])


def per_class(y, p):
    cls = sorted(y.unique())
    return dict(zip(cls, recall_score(y, p, labels=cls, average=None)))


def main():
    full = pd.read_pickle(CLEAN)
    dk = load_darknet()
    dk = dk[dk[LABEL] != "Tor"]
    rows = []
    for variant, data in [("with other", full), ("without other", full[full[LABEL] != "other"])]:
        cols = feature_cols(data)
        fo, fd = feature_sets(data, cols), feature_sets(dk, cols)
        tr, te, _ = unseen_host(data)
        for fs in FSETS:
            for seed in SEEDS:
                if variant == "without other":
                    m = fit(fo[fs].loc[tr], data.loc[tr, LABEL], seed)
                    r = per_class(data.loc[te, LABEL], m.predict(fo[fs].loc[te]))
                    rows.append({"experiment": "unseen host", "variant": variant, "features": fs,
                                 "seed": seed, "mean_recall": np.mean(list(r.values())), **r})
                m = fit(fo[fs], data[LABEL], seed)
                r = per_class(dk[LABEL], m.predict(fd[fs]))
                rows.append({"experiment": "ours->Darknet", "variant": variant, "features": fs,
                             "seed": seed, "mean_recall": np.mean(list(r.values())), **r})
                print(variant, fs, seed, "done", flush=True)
    res = pd.DataFrame(rows)
    res.round(4).to_csv(OUT / "seed_runs.csv", index=False)

    num = [c for c in res.columns if c not in ("experiment", "variant", "features", "seed")]
    agg = res.groupby(["experiment", "variant", "features"])[num].agg(["mean", "std"])
    fmt = pd.DataFrame({c: agg[(c, "mean")].map("{:.3f}".format) + " ± " + agg[(c, "std")].map("{:.3f}".format)
                        for c in num if agg[(c, "mean")].notna().any()})
    fmt.to_csv(OUT / "mean_std.csv")
    log("Mean ± std over 5 seeds (recall):\n" + fmt.to_string())

    log("\nPaired difference invariant - (cleaned - init window), mean recall, same seed:")
    for (exp, var), g in res.groupby(["experiment", "variant"]):
        p = g.pivot(index="seed", columns="features", values="mean_recall")
        d = p["invariant"] - p["cleaned - init window"]
        verdict = "consistent" if (d > 0).all() or (d < 0).all() else "mixed sign -> not reliable"
        log(f"  {exp:14s} {var:14s} diff = {d.mean():+.3f} ± {d.std():.3f}  ({verdict})")
    log.save(OUT / "taskC_report.txt")


if __name__ == "__main__":
    main()
