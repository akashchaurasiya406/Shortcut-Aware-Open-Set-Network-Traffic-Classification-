"""Phases 7-8 (+9) - Open-set rejection and incremental learning (O4, O5, RQ3).

Protocol: leave-one-class-out, rotating through all six classes. The held-out class
is "unknown". Train/test follow the time-forward split, so the model is always
tested on later traffic (Phase 9: open-set under an environment split).
Both the cleaned and the invariant feature sets are evaluated.

Phase 7 - rejection scores (higher = more likely unknown)
  maxprob : 1 - max class probability of a Random Forest
  iforest : Isolation Forest fitted on known training flows
  knn_dist: mean distance to the 5 nearest known training flows (quantile-normalised)
  Metrics : AUROC known-vs-unknown, and unknown detection rate when the threshold
            keeps 95% of known training flows (threshold set on training data only).

Phase 8 - add the unknown class from k = 10, 50, 100 labelled flows
  retrain   : full retraining on old data + k new flows (upper bound, most expensive)
  add_trees : keep the old forest; train a small forest on k new flows + a replay
              buffer of 200 flows per old class; average the probabilities
  prototype : nearest class mean in normalised space (no training at all)
  Metrics   : recall on the new class and mean recall on the old classes.

Output: results/phase7_8/
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import QuantileTransformer

from common import LABEL, SEED, Logger, feature_cols, load_clean, results_dir
from features import feature_sets
from splits import time_forward

OUT = results_dir("phase7_8")
RNG = np.random.default_rng(SEED)
MAX_OLD_TRAIN = 60_000
KS = [10, 50, 100]


def strat_sample(idx, y, n, seed=SEED):
    s = y.loc[idx].sample(frac=1, random_state=seed)
    return s.groupby(s).head(max(1, n // s.nunique())).index


def rf(n=100):
    return RandomForestClassifier(n_estimators=n, n_jobs=-1, random_state=SEED, class_weight="balanced_subsample")


def openset_scores(X, y, tr_known, te):
    out = {}
    m = rf().fit(X.loc[tr_known], y.loc[tr_known])
    out["maxprob"] = (1 - m.predict_proba(X.loc[tr_known]).max(1), 1 - m.predict_proba(X.loc[te]).max(1))
    iso = IsolationForest(n_estimators=200, random_state=SEED, n_jobs=-1).fit(X.loc[tr_known])
    out["iforest"] = (-iso.score_samples(X.loc[tr_known]), -iso.score_samples(X.loc[te]))
    qt = QuantileTransformer(output_distribution="normal", random_state=SEED).fit(X.loc[tr_known])
    ref = strat_sample(tr_known, y, 30_000)
    nn = NearestNeighbors(n_neighbors=6, n_jobs=-1).fit(qt.transform(X.loc[ref]))
    d_tr = nn.kneighbors(qt.transform(X.loc[strat_sample(tr_known, y, 10_000, seed=1)]))[0][:, 1:].mean(1)
    out["knn_dist"] = (d_tr, nn.kneighbors(qt.transform(X.loc[te]))[0][:, :5].mean(1))
    return m, out


def incremental(X, y, tr_old, tr_new_pool, te, new_cls, old_model):
    rows = []
    old_classes = sorted(y.loc[tr_old].unique())
    classes = old_classes + [new_cls]
    qt = QuantileTransformer(output_distribution="normal", random_state=SEED).fit(X.loc[tr_old])
    protos_old = pd.DataFrame(qt.transform(X.loc[tr_old]), index=tr_old).groupby(y.loc[tr_old]).mean()
    replay = strat_sample(tr_old, y, 200 * len(old_classes))
    yte = y.loc[te]
    for k in KS:
        if len(tr_new_pool) < k:
            continue
        new = pd.Index(RNG.choice(tr_new_pool, k, replace=False))
        preds = {}
        preds["retrain"] = rf().fit(X.loc[tr_old.append(new)], y.loc[tr_old.append(new)]).predict(X.loc[te])
        small = rf(50).fit(X.loc[replay.append(new)], y.loc[replay.append(new)])
        p_old = np.c_[old_model.predict_proba(X.loc[te]), np.zeros(len(te))]
        p_new = small.predict_proba(X.loc[te])[:, [list(small.classes_).index(c) for c in classes]]
        preds["add_trees"] = np.array(classes)[(0.5 * p_old + 0.5 * p_new).argmax(1)]
        protos = pd.concat([protos_old, pd.DataFrame(qt.transform(X.loc[new])).mean().to_frame(new_cls).T])
        d = ((qt.transform(X.loc[te])[:, None, :] - protos.values[None]) ** 2).sum(-1)
        preds["prototype"] = protos.index.values[d.argmin(1)]
        for meth, p in preds.items():
            rec = recall_score(yte, p, labels=classes, average=None)
            rows.append({"k": k, "method": meth, "new_recall": rec[-1], "old_mean_recall": rec[:-1].mean()})
    return rows


def main():
    log = Logger()
    df = load_clean()
    y = df[LABEL]
    tr_all, te_all, _ = time_forward(df)
    sets = feature_sets(df, feature_cols(df))
    os_rows, inc_rows = [], []
    for fs_name in ["cleaned (all 75)", "invariant"]:
        X = sets[fs_name]
        for unk in sorted(y.unique()):
            tr_known = tr_all[y.loc[tr_all] != unk]
            tr_known = strat_sample(tr_known, y, MAX_OLD_TRAIN)
            te = te_all
            is_unk = (y.loc[te] == unk).values
            model, scores = openset_scores(X, y, tr_known, te)
            for meth, (s_tr, s_te) in scores.items():
                thr = np.quantile(s_tr, 0.95)
                os_rows.append({"features": fs_name, "unknown": unk, "method": meth,
                                "auroc": roc_auc_score(is_unk, s_te),
                                "unknown_detected@95known": (s_te[is_unk] > thr).mean(),
                                "known_kept": (s_te[~is_unk] <= thr).mean()})
            log(f"{fs_name:18s} unknown={unk:6s} AUROC " +
                " ".join(f"{r['method']}={r['auroc']:.3f}" for r in os_rows[-3:]))
            pool = tr_all[y.loc[tr_all] == unk]
            for r in incremental(X, y, tr_known, pool, te, unk, model):
                inc_rows.append({"features": fs_name, "new_class": unk, **r})

    os_df, inc_df = pd.DataFrame(os_rows), pd.DataFrame(inc_rows)
    os_df.round(4).to_csv(OUT / "openset_results.csv", index=False)
    inc_df.round(4).to_csv(OUT / "incremental_results.csv", index=False)

    log("\nPhase 7 - open-set, averaged over the 6 held-out classes:\n" +
        os_df.groupby(["features", "method"])[["auroc", "unknown_detected@95known", "known_kept"]]
        .mean().round(3).to_string())
    log("\nPhase 7 - AUROC per held-out class (invariant features):\n" +
        os_df[os_df.features == "invariant"].pivot(index="unknown", columns="method", values="auroc").round(3).to_string())
    log("\nPhase 8 - incremental learning, averaged over the 6 new classes:\n" +
        inc_df.groupby(["features", "method", "k"])[["new_recall", "old_mean_recall"]].mean().round(3).to_string())
    log.save(OUT / "phase7_8_report.txt")


if __name__ == "__main__":
    main()
