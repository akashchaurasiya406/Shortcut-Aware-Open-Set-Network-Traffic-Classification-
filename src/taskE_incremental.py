"""Task E - Better lightweight incremental learning (improves Phase 8 / O5).

Problem from Phase 8: 'add_trees' (average old forest + small new forest) keeps old
classes perfect but reaches only ~0.77 recall on the new class, vs ~0.98 for full
retraining. Two lightweight alternatives are tested here:

  gated     : old model untouched + a small binary "new-class detector" RF trained on
              the k new flows vs a replay buffer of old flows. If the detector says
              "new" (p > 0.5) the flow gets the new label, otherwise the old model decides.
              Cost: one small forest on (k + 200*classes) flows.
  replay_rf : a fresh RF on the replay buffer (200 flows per old class) + the k new flows.
              The old 60k-flow training set is NOT needed - only the small buffer is kept.
  retrain   : full retraining (upper bound), as in Phase 8.
  add_trees : Phase 8 baseline, for reference.

Same protocol as Phase 8: without 'other', time-forward split, leave-one-class-out,
k = 10 / 50 / 100. Fit time is recorded to show the cost.

Output: results/taskE/
"""
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score

from common import CLEAN, LABEL, RESULTS, SEED, Logger, feature_cols
from features import feature_sets
from splits import time_forward

OUT = RESULTS / "taskE"
OUT.mkdir(exist_ok=True)
log = Logger()
KS = [10, 50, 100]
RNG = np.random.default_rng(SEED)


def strat(idx, y, n, seed=SEED):
    s = y.loc[idx].sample(frac=1, random_state=seed)
    return s.groupby(s).head(max(1, n // s.nunique())).index


def rf(n=100, **kw):
    return RandomForestClassifier(n_estimators=n, n_jobs=-1, random_state=SEED,
                                  class_weight="balanced_subsample", **kw)


def timed(f):
    t = time.perf_counter()
    out = f()
    return out, time.perf_counter() - t


def main():
    df = pd.read_pickle(CLEAN)
    df = df[df[LABEL] != "other"]
    y = df[LABEL]
    tr_all, te, _ = time_forward(df)
    yte = y.loc[te]
    rows = []
    for fs, X in feature_sets(df, feature_cols(df)).items():
        if fs == "cleaned - init window":
            continue
        Xte = X.loc[te]
        for unk in sorted(y.unique()):
            tr_old = strat(tr_all[y.loc[tr_all] != unk], y, 60_000)
            old = rf().fit(X.loc[tr_old], y.loc[tr_old])
            old_pred = old.predict(Xte)
            p_old_full = old.predict_proba(Xte)
            old_classes = list(old.classes_)
            classes = old_classes + [unk]
            replay = strat(tr_old, y, 200 * len(old_classes))
            pool = tr_all[y.loc[tr_all] == unk]
            for k in KS:
                new = pd.Index(RNG.choice(pool, k, replace=False))
                preds, cost = {}, {}

                m, cost["retrain"] = timed(lambda: rf().fit(X.loc[tr_old.append(new)], y.loc[tr_old.append(new)]))
                preds["retrain"] = m.predict(Xte)

                small, cost["add_trees"] = timed(lambda: rf(50).fit(X.loc[replay.append(new)], y.loc[replay.append(new)]))
                p_new = small.predict_proba(Xte)[:, [list(small.classes_).index(c) for c in classes]]
                p_old = np.c_[p_old_full, np.zeros(len(te))]
                preds["add_trees"] = np.array(classes)[(0.5 * p_old + 0.5 * p_new).argmax(1)]

                idx = replay.append(new)
                is_new = np.r_[np.zeros(len(replay)), np.ones(k)]
                det, cost["gated"] = timed(lambda: rf(100).fit(X.loc[idx], is_new))
                p = det.predict_proba(Xte)[:, 1]
                preds["gated"] = np.where(p > 0.5, unk, old_pred)

                m, cost["replay_rf"] = timed(lambda: rf(100).fit(X.loc[idx], y.loc[idx]))
                preds["replay_rf"] = m.predict(Xte)

                for meth, pr in preds.items():
                    rec = recall_score(yte, pr, labels=classes, average=None)
                    rows.append({"features": fs, "new_class": unk, "k": k, "method": meth,
                                 "new_recall": rec[-1], "old_mean_recall": rec[:-1].mean(),
                                 "fit_seconds": cost[meth]})
            print(fs, unk, "done", flush=True)
    res = pd.DataFrame(rows)
    res.round(4).to_csv(OUT / "incremental_improved.csv", index=False)
    summ = res.groupby(["features", "method", "k"])[["new_recall", "old_mean_recall", "fit_seconds"]].mean()
    summ.round(3).to_csv(OUT / "summary.csv")
    log("Incremental learning, averaged over the 5 classes (without 'other'):\n" + summ.round(3).to_string())
    log("\nNew-class recall per class, k=50, invariant features:\n" +
        res[(res.k == 50) & (res.features == "invariant")]
        .pivot(index="new_class", columns="method", values="new_recall").round(3).to_string())
    log.save(OUT / "taskE_report.txt")


if __name__ == "__main__":
    main()
