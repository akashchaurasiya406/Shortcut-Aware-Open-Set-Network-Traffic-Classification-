"""Part C on the public datasets + a cross-dataset RobustFlow test.

1. Open world (per dataset with >= 4 classes): leave-one-class-out on cleaned data
   (duplicates and identifiers removed). Training uses the earliest 70% of each class when
   timestamps exist, otherwise a random 70%.
   - rejection AUROC: 1 - max RF probability, k-NN distance, Isolation Forest
   - incremental learning with k = 10 flows of the held-out class: full retraining vs
     replay-RF (fresh forest on 200 flows per old class + the new flows)
2. Cross-dataset Tor detection: train on ISCX-Tor2016 (Tor vs non-Tor), test on
   CIC-Darknet2020 (Tor vs Non-Tor) and the reverse, using the features both releases share.
   Standard RF (shared features + ports) vs RobustFlow (R1 + W + P).
Output: results/openworld/
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import QuantileTransformer

from .datasets import ADAPTERS, ROOT
from .robust import RobustFlow, finite, service_port

OUT = ROOT / "results" / "openworld"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42


def rf(n=150):
    return RandomForestClassifier(n_estimators=n, n_jobs=-1, random_state=SEED, class_weight="balanced_subsample")


def strat(idx, y, n, seed=SEED):
    s = y.loc[idx].sample(frac=1, random_state=seed)
    return s.groupby(s).head(max(1, n // s.nunique())).index


def clean_split(fd, n=60_000):
    y = fd.y
    if len(y) > n:
        y = y.sample(frac=1, random_state=SEED).groupby(y).head(n // y.nunique())
    ci = fd.X.loc[y.index].assign(_y=y.values).drop_duplicates().index
    yc = fd.y.loc[ci]
    if fd.time is not None and fd.time.notna().mean() > 0.9:
        order = fd.time.loc[ci].sort_values(kind="stable").index
        yo = yc.loc[order]
        rank = yo.groupby(yo).cumcount() / yo.map(yo.value_counts())
        return order[rank.values < 0.7], order[rank.values >= 0.7], "time-forward"
    rng = np.random.default_rng(SEED)
    m = rng.random(len(ci)) < 0.7
    return ci[m], ci[~m], "random (no timestamps)"


def open_world(name):
    fd = ADAPTERS[name]()
    X, y = finite(fd.X), fd.y
    tr, te, split = clean_split(fd)
    rows = []
    for unk in sorted(y.loc[tr].unique()):
        known_tr = tr[(y.loc[tr] != unk).values]
        if (y.loc[te] == unk).sum() < 20 or (y.loc[tr] == unk).sum() < 30:
            continue
        known_tr = strat(known_tr, y, 30_000)
        is_unk = (y.loc[te] == unk).values
        m = rf().fit(X.loc[known_tr], y.loc[known_tr])
        s_max = 1 - m.predict_proba(X.loc[te]).max(1)
        iso = IsolationForest(n_estimators=200, random_state=SEED, n_jobs=-1).fit(X.loc[known_tr])
        s_iso = -iso.score_samples(X.loc[te])
        qt = QuantileTransformer(output_distribution="normal", random_state=SEED).fit(X.loc[known_tr])
        nn = NearestNeighbors(n_neighbors=5, n_jobs=-1).fit(qt.transform(X.loc[strat(known_tr, y, 15_000)]))
        s_knn = nn.kneighbors(qt.transform(X.loc[te]))[0].mean(1)
        # incremental: k = 10 flows of the new class
        pool = tr[(y.loc[tr] == unk).values]
        new = pd.Index(np.random.default_rng(SEED).choice(pool, 10, replace=False))
        classes = sorted(set(y.loc[known_tr])) + [unk]
        full = rf().fit(X.loc[known_tr.append(new)], y.loc[known_tr.append(new)]).predict(X.loc[te])
        buf = strat(known_tr, y, 200 * (len(classes) - 1)).append(new)
        rep = rf().fit(X.loc[buf], y.loc[buf]).predict(X.loc[te])
        yte = y.loc[te]
        rec = lambda p: recall_score(yte, p, labels=classes, average=None)
        rf_, rr = rec(full), rec(rep)
        rows.append({"dataset": fd.name, "task": fd.task, "split": split, "unknown": unk,
                     "auroc_maxprob": roc_auc_score(is_unk, s_max), "auroc_knn": roc_auc_score(is_unk, s_knn),
                     "auroc_iforest": roc_auc_score(is_unk, s_iso),
                     "new_recall_retrain": rf_[-1], "old_recall_retrain": rf_[:-1].mean(),
                     "new_recall_replay": rr[-1], "old_recall_replay": rr[:-1].mean()})
        r = rows[-1]
        print(f"  {name} unknown={unk}: AUROC maxprob {r['auroc_maxprob']:.2f} knn {r['auroc_knn']:.2f} iforest {r['auroc_iforest']:.2f} | "
              f"new-class recall retrain {r['new_recall_retrain']:.2f} replay {r['new_recall_replay']:.2f}", flush=True)
    return rows


def cross_tor():
    tor = ADAPTERS["tor_a"]()
    dk = ADAPTERS["darknet_cat"]()
    keep = dk.y.isin(["Tor", "Non-Tor"]).values
    dX, dy = dk.X[keep], dk.y[keep].map({"Tor": "TOR", "Non-Tor": "nonTOR"})
    dhost, dident = dk.host[keep], dk.ident[keep].rename(columns={"Src Port": "Source Port", "Dst Port": "Destination Port"})
    common = [c for c in tor.X.columns if c in dX.columns]
    rows = []
    for src, dst in [("ISCX-Tor2016", "CIC-Darknet2020"), ("CIC-Darknet2020", "ISCX-Tor2016")]:
        if src == "ISCX-Tor2016":
            Xa, ya, ha, ia, Xb, yb, ib = tor.X[common], tor.y, tor.host, tor.ident, dX[common], dy, dident
        else:
            Xa, ya, ha, ia, Xb, yb, ib = dX[common], dy, dhost, dident, tor.X[common], tor.y, tor.ident
        labels = ["TOR", "nonTOR"]
        pub_a = pd.concat([Xa, ia[["Source Port", "Destination Port", "Protocol"]]], axis=1)
        pub_b = pd.concat([Xb, ib[["Source Port", "Destination Port", "Protocol"]]], axis=1)
        std = rf(200).fit(finite(pub_a), ya).predict(finite(pub_b))
        rfw = RobustFlow(weights=True, port=True).fit(Xa, ya, ha, service_port(ia)).predict(Xb, service_port(ib))
        r1 = RobustFlow().fit(Xa, ya).predict(Xb)
        for name, p in [("standard", std), ("R1", r1), ("RobustFlow", rfw)]:
            rows.append({"train": src, "test": dst, "model": name, "macro_f1": f1_score(yb, p, labels=labels, average="macro"),
                         "tor_recall": recall_score(yb, p, labels=["TOR"], average="macro"),
                         "nontor_recall": recall_score(yb, p, labels=["nonTOR"], average="macro")})
            print(f"  cross {src} -> {dst} {name}: macro-F1 {rows[-1]['macro_f1']:.3f} (Tor recall {rows[-1]['tor_recall']:.2f})", flush=True)
    pd.DataFrame(rows).round(3).to_csv(OUT / "cross_tor.csv", index=False)
    print(f"  shared features: {len(common)}")


if __name__ == "__main__":
    allrows = []
    for n in ["darknet_cat", "darknet_app", "tor_b", "vnat", "iscx_vpn"]:
        try:
            allrows += open_world(n)
        except Exception as e:
            print(f"[{n}] FAILED {e!r}", flush=True)
    res = pd.DataFrame(allrows)
    res.round(3).to_csv(OUT / "open_world.csv", index=False)
    print(res.groupby(["dataset", "task"])[["auroc_maxprob", "auroc_knn", "auroc_iforest", "new_recall_retrain",
                                            "new_recall_replay", "old_recall_retrain", "old_recall_replay"]].mean().round(3).to_string())
    cross_tor()
