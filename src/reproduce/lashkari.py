"""Reproduction of Lashkari, Draper-Gil, Mamun & Ghorbani (2017),
"Characterization of Tor Traffic using Time based Features", ICISSP 2017 - and re-evaluation
under honest protocols.

Paper protocol (Section 4): Weka; 80% "testing" set with 10-fold cross-validation and a 20% validation
set; InfoGain + Ranker feature selection (14 features in Scenario A, 15 in Scenario B); weighted
average precision and recall.
  Scenario A (Tor vs non-Tor): ZeroR, C4.5, k-NN          -> reported C4.5 Tor P/R 0.948/0.934
  Scenario B (8 Tor applications): Random Forest, C4.5, k-NN -> reported weighted P/R
                                   RF 0.843/0.838, C4.5 0.788/0.790, k-NN 0.705/0.705
Weka defaults are mirrored in scikit-learn: J48 -> entropy tree with min 2 samples per leaf;
IBk -> 1-NN on min-max-normalised features; RandomForest -> 100 trees, int(log2(M))+1 features.

Protocols compared
  P1 paper      : stratified random 80/20, features ranked by information gain on the 80% part
  P2 dedup      : P1 after removing exact duplicate flows
  P3 unseen endpoint : P2, but the remote endpoint (the Tor entry node / server IP) of the
                       validation flows never appears in training
Note: the paper uses the 15-second flow files; the available release here is the 5-second one
(Scenario-*-merged_5s.csv). Set FILE_SECONDS below if the 15 s files are added.
Output: results/reproduce/lashkari_*.csv
"""
import ipaddress

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier

from src.flowaudit.datasets import EXT, ROOT

OUT = ROOT / "results" / "reproduce"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
FILE_SECONDS = "5s"
ID = ["Source IP", "Source Port", "Destination IP", "Destination Port", "Protocol"]
N_FEATURES = {"A": 14, "B": 15}
REPORTED = {("A", "C4.5"): (0.992, 0.992), ("B", "RF"): (0.843, 0.838), ("B", "C4.5"): (0.788, 0.790),
            ("B", "KNN"): (0.705, 0.705)}   # A: weighted values from the C4.5 confusion matrix in the paper


def load(scen):
    d = pd.read_csv(EXT / "ISCX-Tor2016" / f"Scenario-{scen}-merged_{FILE_SECONDS}.csv", low_memory=False)
    d.columns = [c.strip() for c in d.columns]
    feats = [c for c in d.columns if c not in ID + ["label"]]
    X = d[feats].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0)
    y = d["label"].astype(str).str.strip()
    # remote endpoint: the IP that is not the private capture machine
    def remote(r):
        s, t = r["Source IP"], r["Destination IP"]
        try:
            return t if ipaddress.ip_address(s.strip()).is_private else s
        except ValueError:
            return s
    ep = d[["Source IP", "Destination IP"]].astype(str).apply(remote, axis=1)
    return X, y, ep


def classifiers(scen, n_feat):
    c45 = DecisionTreeClassifier(criterion="entropy", min_samples_leaf=2, random_state=SEED)
    knn = make_pipeline(MinMaxScaler(), KNeighborsClassifier(n_neighbors=1))
    if scen == "A":
        return {"ZeroR": DummyClassifier(strategy="most_frequent"), "C4.5": c45, "KNN": knn}
    return {"RF": RandomForestClassifier(n_estimators=100, max_features=int(np.log2(n_feat)) + 1, n_jobs=-1,
                                         random_state=SEED), "C4.5": c45, "KNN": knn}


def infogain_top(X, y, k):
    mi = mutual_info_classif(X, y, random_state=SEED)
    return list(X.columns[np.argsort(mi)[::-1][:k]])


def wpr(y, p):
    return (precision_score(y, p, average="weighted", zero_division=0), recall_score(y, p, average="weighted", zero_division=0))


def run(scen):
    X, y, ep = load(scen)
    rows = []

    def protocol(name, tr, te):
        sel = infogain_top(X.loc[tr], y.loc[tr], N_FEATURES[scen])
        for mname, m in classifiers(scen, len(sel)).items():
            cvp = cross_val_predict(m, X.loc[tr, sel], y.loc[tr], cv=StratifiedKFold(10, shuffle=True, random_state=SEED))
            cv_p, cv_r = wpr(y.loc[tr], cvp)
            p = m.fit(X.loc[tr, sel], y.loc[tr]).predict(X.loc[te, sel])
            vp, vr = wpr(y.loc[te], p)
            rep = REPORTED.get((scen, mname), (None, None))
            rows.append({"scenario": scen, "protocol": name, "model": mname, "cv10_precision": cv_p, "cv10_recall": cv_r,
                         "val_precision": vp, "val_recall": vr, "paper_val_precision": rep[0], "paper_val_recall": rep[1],
                         "n_train": len(tr), "n_val": len(te), "features": "; ".join(sel)})
            if scen == "A":
                rows[-1]["tor_recall"] = recall_score(y.loc[te], p, labels=["TOR"], average="macro", zero_division=0)
        print(f"  [{scen}] {name}: " + ", ".join(f"{r['model']} P/R {r['val_precision']:.3f}/{r['val_recall']:.3f}"
                                               for r in rows if r["protocol"] == name), flush=True)

    idx = X.index
    tr, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=SEED)
    protocol("P1 paper (random 80/20)", tr, te)
    keep = ~X.assign(_y=y.values).duplicated()
    ci = idx[keep.values]
    tr, te = train_test_split(ci, test_size=0.2, stratify=y.loc[ci], random_state=SEED)
    protocol(f"P2 duplicates removed ({(~keep).sum():,} dropped)", tr, te)
    rng = np.random.default_rng(SEED)
    eps, best = ep.loc[ci].unique(), None
    for _ in range(200):
        test_ep = set(rng.choice(eps, max(1, int(len(eps) * 0.2)), replace=False))
        m = ep.loc[ci].isin(test_ep).values
        cov = len(set(y.loc[ci][~m]) & set(y.loc[ci][m]))
        frac = m.mean()
        score = (cov, -abs(frac - 0.2))
        if best is None or score > best[0]:
            best = (score, m)
    m = best[1]
    labels_both = set(y.loc[ci][~m]) & set(y.loc[ci][m])
    te = ci[m][y.loc[ci[m]].isin(labels_both).values]
    protocol(f"P3 unseen remote endpoints ({len(labels_both)} classes in test)", ci[~m], te)
    return rows


def main():
    allr = []
    for scen in ["A", "B"]:
        allr += run(scen)
    res = pd.DataFrame(allr)
    res.round(4).to_csv(OUT / "lashkari_results.csv", index=False)
    print(res[["scenario", "protocol", "model", "val_precision", "val_recall", "paper_val_precision", "paper_val_recall"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
