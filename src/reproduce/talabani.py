"""Reproduction of Talabani, Abdul & Mohammed Saleh (2025),
"DNS over HTTPS Tunneling Detection System Based on Selected Features via Ant Colony Optimization",
Future Internet 17(5), 211 - and re-evaluation under correct and honest protocols.

Paper pipeline (Section 3): label encoding -> imputation -> min-max scaling -> SMOTE on the whole
dataset -> 70/30 train/test split -> ACO feature selection (15 of 29 features) -> XGBoost, RF, k-NN
with the tuned parameters of Table 1 -> accuracy / precision / recall / F1 on the hold-out set.

Tasks: binary (benign DoH vs malicious DoH) and multiclass (non-DoH, benign DoH, malicious DoH).

Protocols compared
  P1 paper      : exactly the order above (SMOTE BEFORE the split -> synthetic rows in the test set)
  P2 corrected  : split first, SMOTE on training data only, test on real flows only
  P3 host       : P2 + duplicates removed + clients (SourceIP) disjoint between training and test
  P4 time       : P2 + duplicates removed + earliest 70% of each class trains, latest 30% tests

Deviations, all forced by an 8 GB laptop and stated in the thesis:
  - non-DoH is subsampled to 250,000 flows (paper: 897,493); benign (19,807) and malicious
    (249,836) DoH are used in full, so the minority class keeps the paper's imbalance
  - ACO uses the paper's 30 ants, evaporation 0.5 and alpha = 1, but 15 iterations instead of 500,
    and scores each subset with the paper's RF on a 12,000-flow subsample of the training data
  - the paper's CNN is not reproduced (classical models only)
Output: results/reproduce/talabani_*.csv
"""
import time
import zipfile

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBClassifier

from src.flowaudit.datasets import EXT, ROOT

OUT = ROOT / "results" / "reproduce"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
ZIP = EXT / "CIRA-CIC-DoHBrw-2020" / "CSVs" / "Total_CSVs.zip"
ID_COLS = ["SourceIP", "DestinationIP", "SourcePort", "DestinationPort", "TimeStamp"]


# ---------------------------------------------------------------- data
def load():
    parts = []
    with zipfile.ZipFile(ZIP) as z:
        for name, label, n in [("l1-nondoh.csv", "NonDoH", 250_000), ("l2-benign.csv", "BenignDoH", None),
                               ("l2-malicious.csv", "MaliciousDoH", None)]:
            with z.open(name) as f:
                d = pd.read_csv(f, low_memory=False)
            if n and len(d) > n:
                d = d.sample(n, random_state=SEED)
            d["Class"] = label
            parts.append(d.drop(columns=["Label"], errors="ignore"))
            print(f"  loaded {name}: {len(d):,} flows", flush=True)
    d = pd.concat(parts, ignore_index=True)
    d["TimeStamp"] = pd.to_datetime(d["TimeStamp"], errors="coerce")
    feats = [c for c in d.columns if c not in ID_COLS + ["Class"]]
    d[feats] = d[feats].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    return d, feats


# ---------------------------------------------------------------- models with the paper's Table 1 parameters
def models(n_classes):
    return {
        "XGBoost": XGBClassifier(learning_rate=0.5, max_depth=7, n_estimators=100, tree_method="hist", n_jobs=-1,
                                 random_state=SEED, eval_metric="mlogloss" if n_classes > 2 else "logloss"),
        "RF": RandomForestClassifier(n_estimators=95, max_depth=8, min_samples_split=3, n_jobs=-1, random_state=SEED),
        "KNN": KNeighborsClassifier(n_neighbors=8, metric="euclidean", n_jobs=-1),
    }


# ---------------------------------------------------------------- ACO feature selection (paper Section 3.2)
def aco_select(X, y, n_select=15, ants=30, iters=15, rho=0.5, alpha=1.0, beta=1.0, eval_n=12_000):
    rng = np.random.default_rng(SEED)
    Xa, ya = X, y
    if len(X) > eval_n:
        Xa, _, ya, _ = train_test_split(X, y, train_size=eval_n, stratify=y, random_state=SEED)
    Xt, Xv, yt, yv = train_test_split(Xa, ya, test_size=0.3, stratify=ya, random_state=SEED)
    eta = RandomForestClassifier(n_estimators=95, max_depth=8, min_samples_split=3, n_jobs=-1,
                                 random_state=SEED).fit(Xt, yt).feature_importances_ + 1e-6   # heuristic = importance
    tau = np.ones(X.shape[1])
    best, best_acc = None, -1
    cache = {}
    for it in range(iters):
        delta = np.zeros_like(tau)
        for _ in range(ants):
            chosen, avail = [], list(range(X.shape[1]))
            while len(chosen) < n_select:
                w = (tau[avail] ** alpha) * (eta[avail] ** beta)
                pick = rng.choice(len(avail), p=w / w.sum())
                chosen.append(avail.pop(pick))
            key = tuple(sorted(chosen))
            if key not in cache:
                m = RandomForestClassifier(n_estimators=40, max_depth=8, min_samples_split=3, n_jobs=-1,
                                           random_state=SEED).fit(Xt[:, key], yt)
                cache[key] = accuracy_score(yv, m.predict(Xv[:, key]))
            acc = cache[key]
            delta[list(key)] += acc
            if acc > best_acc:
                best, best_acc = key, acc
        tau = (1 - rho) * tau + delta
    return list(best), best_acc


# ---------------------------------------------------------------- one experiment
def evaluate(Xtr, ytr, Xte, yte, feat_idx, n_classes, labels):
    rows = []
    for name, m in models(n_classes).items():
        t = time.time()
        m.fit(Xtr[:, feat_idx], ytr)
        p = m.predict(Xte[:, feat_idx])
        rows.append({"model": name, "accuracy": accuracy_score(yte, p),
                     "precision": precision_score(yte, p, average="macro", zero_division=0),
                     "recall": recall_score(yte, p, average="macro", zero_division=0),
                     "f1": f1_score(yte, p, average="macro", zero_division=0),
                     "n_train": len(ytr), "n_test": len(yte), "fit_s": round(time.time() - t, 1)})
    return rows


def run_task(d, feats, task):
    if task == "binary":
        d = d[d.Class != "NonDoH"]
    classes = sorted(d.Class.unique())
    enc = {c: i for i, c in enumerate(classes)}
    y_all = d.Class.map(enc).to_numpy()
    X_raw = d[feats].fillna(d[feats].median())                         # imputation
    results = []

    def protocol(name, tr_idx, te_idx, smote_before_split=False):
        t = time.time()
        if smote_before_split:   # P1: scale + SMOTE on everything, then split
            X = MinMaxScaler().fit_transform(X_raw)
            Xs, ys = SMOTE(random_state=SEED).fit_resample(X, y_all)
            Xtr, Xte, ytr, yte = train_test_split(Xs, ys, test_size=0.3, random_state=SEED)
            synth = (len(ys) - len(y_all)) / len(ys)
        else:                    # P2-P4: split given, scaler and SMOTE fitted on training only
            sc = MinMaxScaler().fit(X_raw.iloc[tr_idx])
            Xtr0, Xte = sc.transform(X_raw.iloc[tr_idx]), sc.transform(X_raw.iloc[te_idx])
            ytr0, yte = y_all[tr_idx], y_all[te_idx]
            Xtr, ytr = SMOTE(random_state=SEED).fit_resample(Xtr0, ytr0)
            synth = 0.0
        sel, acc = aco_select(Xtr, ytr)
        rows = evaluate(Xtr, ytr, Xte, yte, sel, len(classes), classes)
        for r in rows:
            r |= {"task": task, "protocol": name, "aco_val_acc": round(acc, 4),
                  "selected": "; ".join(feats[i] for i in sel), "synthetic_share_of_data": round(synth, 3)}
        results.extend(rows)
        print(f"  [{task}] {name}: " + ", ".join(f"{r['model']} acc {r['accuracy']:.4f} F1 {r['f1']:.4f}" for r in rows)
              + f"  ({time.time() - t:.0f}s)", flush=True)

    idx = np.arange(len(d))
    protocol("P1 paper (SMOTE before split)", None, None, smote_before_split=True)
    tr, te = train_test_split(idx, test_size=0.3, stratify=y_all, random_state=SEED)
    protocol("P2 corrected (SMOTE on training only)", tr, te)
    # honest splits on de-duplicated data
    keep = ~pd.DataFrame(X_raw).assign(_y=y_all).duplicated().to_numpy()
    ci = idx[keep]
    host = d["SourceIP"].astype(str).to_numpy()
    rng = np.random.default_rng(SEED)
    hosts, best = np.unique(host[ci]), None
    for _ in range(60):
        th = set(rng.choice(hosts, max(1, int(len(hosts) * 0.3)), replace=False))
        m = np.isin(host[ci], list(th))
        cov = len(set(y_all[ci][~m]) & set(y_all[ci][m]))
        bal = min(m.mean(), 1 - m.mean())
        if best is None or (cov, bal) > best[0]:
            best = ((cov, bal), m)
    m = best[1]
    protocol(f"P3 unseen clients ({int(m.sum()):,} test flows)", ci[~m], ci[m])
    ts = d["TimeStamp"].to_numpy()[ci]
    order = ci[np.argsort(ts, kind="stable")]
    yo = y_all[order]
    rank = pd.Series(yo).groupby(yo).cumcount().to_numpy() / pd.Series(yo).map(pd.Series(yo).value_counts()).to_numpy()
    protocol("P4 later traffic (time-forward)", order[rank < 0.7], order[rank >= 0.7])
    return results


def main():
    d, feats = load()
    print(f"  {len(d):,} flows, {len(feats)} features", flush=True)
    allr = []
    for task in ["binary", "multiclass"]:
        allr += run_task(d, feats, task)
        pd.DataFrame(allr).to_csv(OUT / "talabani_results.csv", index=False)
    res = pd.DataFrame(allr)
    piv = res.pivot_table(index=["task", "protocol"], columns="model", values="accuracy").round(4)
    print("\nAccuracy (paper reports binary 0.999 / multiclass 0.995):\n" + piv.to_string())
    piv.to_csv(OUT / "talabani_summary_accuracy.csv")
    res.pivot_table(index=["task", "protocol"], columns="model", values="f1").round(4).to_csv(OUT / "talabani_summary_f1.csv")


if __name__ == "__main__":
    main()
