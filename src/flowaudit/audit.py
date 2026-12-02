"""FlowAudit: model-independent shortcut checks + before/after accuracy for one dataset.

Checks (each returns a finding with a severity: OK / WARN / FAIL)
  D1 exact duplicate rows          
  D2 conflicting duplicates (same features, different label)
  D3 invalid values (NaN / inf / negative durations)      
  D4 constant columns
  E1 extractor timestamp bug (Idle > Flow Duration)       
  E2 mixed time units within the dataset
  S1 single-feature predictability (max macro-F1 of a depth-4 tree on one feature)
  S2 identifier predictability (ports / protocol alone)
  C1 label vs capture host (NMI)    
  C2 label vs capture day (NMI)
  C3 capture host recoverable from features inside a class (confounder predictor)

  
Accuracy (Random Forest, macro-F1 over classes present)
  as_published : random 70/30, duplicates kept, ports/protocol included
  random_clean : random 70/30, duplicates and identifiers removed
  host_disjoint: train and test hosts never overlap (if hosts known)
  time_forward : earliest 70% of each class trains, latest 30% tests (if time known)
  inflation    = as_published - worst environment split
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, normalized_mutual_info_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.tree import DecisionTreeClassifier

SEED = 42


def finite(X):
    return X.replace([np.inf, -np.inf], np.nan).fillna(0)


def f1(y, p, labels=None):
    labels = sorted(set(y)) if labels is None else labels
    return f1_score(y, p, labels=labels, average="macro", zero_division=0)


def sample_idx(y, n):
    if len(y) <= n:
        return y.index
    per = max(2, n // y.nunique())
    return y.sample(frac=1, random_state=SEED).groupby(y).head(per).index


def rf(n=100):
    return RandomForestClassifier(n_estimators=n, n_jobs=-1, random_state=SEED, class_weight="balanced_subsample")


def finding(code, name, value, sev, detail):
    return {"code": code, "check": name, "value": value, "severity": sev, "detail": detail}


# ---------------------------------------------------------------- checks

def data_checks(fd):
    X, y, out = fd.X, fd.y, []
    full = X.assign(_y=y.values)
    dup = full.duplicated().mean()  # dropping duplicated here 
    out.append(finding("D1", "Exact duplicate rows", round(dup * 100, 2), "FAIL" if dup > 0.01 else "WARN" if dup > 0 else "OK",
                       f"{dup:.2%} of rows are exact copies"))

    # removing conflictiong duplicates
    g = full.groupby(list(X.columns), dropna=False)["_y"].nunique()
    conflict = (g > 1).sum() / max(1, len(g))
    out.append(finding("D2", "Conflicting duplicates", round(conflict * 100, 3), "WARN" if conflict > 0 else "OK",
                       f"{conflict:.3%} of distinct feature vectors carry more than one label"))

    # check for invalid values 
    bad = (~np.isfinite(X.to_numpy(dtype=float, na_value=np.nan))).mean()
    neg_cols = [c for c in X.columns if any(k in c.lower() for k in ("duration", "iat", "time")) and (X[c] < 0).any()]
    out.append(finding("D3", "Invalid values", round(bad * 100, 3), "WARN" if bad > 0 or neg_cols else "OK",
                       f"{bad:.3%} NaN/inf cells; negative time columns: {neg_cols[:4]}"))

    # constant columns 
    const = [c for c in X.columns if X[c].nunique(dropna=False) <= 1]
    out.append(finding("D4", "Constant columns", len(const), "WARN" if const else "OK", ", ".join(const[:6])))
    return out



def extractor_checks(fd):
    X, out = fd.X, []
    if {"Idle Max", "Flow Duration"} <= set(X.columns):
        r = (X["Idle Max"] > X["Flow Duration"] * 1.01 + 1e-6).groupby(fd.y.values).mean()
        worst = r.max()
        out.append(finding("E1", "Extractor timestamp bug (Idle > Duration)", round(worst * 100, 1),
                           "FAIL" if worst > 0.05 else "OK",
                           "share of rows per class: " + ", ".join(f"{k} {v:.0%}" for k, v in r.sort_values(ascending=False).head(4).items())))
    else:
        out.append(finding("E1", "Extractor timestamp bug (Idle > Duration)", None, "N/A", "columns not available"))
    cols = {"Flow Packets/s", "Flow Duration", "Total Fwd Packet", "Total Bwd packets"}
    if cols <= set(X.columns):
        n = X["Total Fwd Packet"] + X["Total Bwd packets"]
        ratio = X["Flow Packets/s"] * X["Flow Duration"] / n
        lr = np.log10(ratio.where(np.isfinite(ratio) & (ratio > 0)))
        s = (lr.abs() < 1).mean()
        us = ((lr - 6).abs() < 1).mean()
        mixed = min(s, us) / max(s + us, 1e-9)
        by = pd.DataFrame({"y": fd.y.values, "us": ((lr - 6).abs() < 1).values}).groupby("y")["us"].mean()
        out.append(finding("E2", "Mixed time units", round(mixed * 100, 1), "FAIL" if mixed > 0.02 else "OK",
                           f"seconds {s:.0%} / microseconds {us:.0%} of rows; µs share per class: " +
                           ", ".join(f"{k} {v:.0%}" for k, v in by.items())))
    else:
        out.append(finding("E2", "Mixed time units", None, "N/A", "rate/count columns not available"))
    return out



def single_feature(fd, n=30_000):
    idx = sample_idx(fd.y, n)
    y = fd.y.loc[idx]
    chance = 1 / y.nunique()
    cv = StratifiedKFold(3, shuffle=True, random_state=SEED)

    def score(col):
        p = cross_val_predict(DecisionTreeClassifier(max_depth=4, random_state=SEED), finite(col.to_frame()), y, cv=cv)
        return f1(y, p)

    feats = pd.Series({c: score(fd.X.loc[idx, c]) for c in fd.X.columns}).sort_values(ascending=False)
    out = [finding("S1", "Single-feature predictability", round(feats.iloc[0], 3),
                   "FAIL" if feats.iloc[0] > 0.9 else "WARN" if feats.iloc[0] > 0.7 else "OK",
                   f"best: {feats.index[0]} ({feats.iloc[0]:.3f}); {int((feats > 0.8).sum())} features > 0.80; chance ≈ {chance:.2f}")]
    if fd.ident is not None and len(fd.ident.columns):
        ids = pd.Series({c: score(fd.ident.loc[idx, c]) for c in fd.ident.columns}).sort_values(ascending=False)
        out.append(finding("S2", "Identifier predictability (ports/protocol)", round(ids.iloc[0], 3),
                           "FAIL" if ids.iloc[0] > 0.9 else "WARN" if ids.iloc[0] > 0.6 else "OK",
                           ", ".join(f"{k} {v:.2f}" for k, v in ids.items())))
    return out, feats



def confounder_checks(fd, n_per_group=3000):
    out = []
    if fd.host is not None:
        out.append(finding("C1", "Label vs capture host (NMI)", round(normalized_mutual_info_score(fd.y, fd.host), 3),
                           "FAIL" if normalized_mutual_info_score(fd.y, fd.host) > 0.5 else "WARN", f"{fd.host.nunique()} hosts"))
    else:
        out.append(finding("C1", "Label vs capture host (NMI)", None, "N/A", "no host information released"))
    if fd.time is not None and fd.time.notna().any():
        day = fd.time.dt.strftime("%Y-%m-%d").fillna("NA")
        v = normalized_mutual_info_score(fd.y, day)
        out.append(finding("C2", "Label vs capture day (NMI)", round(v, 3), "FAIL" if v > 0.5 else "WARN" if v > 0.2 else "OK",
                           f"{day.nunique()} days"))
    else:
        out.append(finding("C2", "Label vs capture day (NMI)", None, "N/A", "no timestamps released"))
    if fd.host is not None:
        scores = []
        for cls in fd.y.unique():
            m = (fd.y == cls).values
            h = fd.host[m]
            vc = h.value_counts()
            keep = vc[vc >= 50].index[:10]
            if len(keep) < 2:
                continue
            idx = h[h.isin(keep)].sample(frac=1, random_state=SEED).groupby(h[h.isin(keep)]).head(n_per_group).index
            hh = fd.host.loc[idx]
            p = cross_val_predict(rf(50), finite(fd.X.loc[idx]), hh, cv=StratifiedKFold(3, shuffle=True, random_state=SEED))
            scores.append((cls, len(keep), f1(hh, p)))
        if scores:
            best = max(scores, key=lambda s: s[2] - 1 / s[1])
            out.append(finding("C3", "Host recoverable inside a class", round(best[2], 3),
                               "FAIL" if best[2] > 0.9 else "WARN" if best[2] > 0.7 else "OK",
                               "; ".join(f"{c}: {f:.2f} over {k} hosts" for c, k, f in scores[:5])))
        else:
            out.append(finding("C3", "Host recoverable inside a class", None, "N/A", "no class has ≥ 2 hosts with ≥ 50 flows"))
    return out


# ---------------------------------------------------------------- accuracy before / after
def _fit_score(Xtr, ytr, Xte, yte):
    labels = sorted(set(ytr) & set(yte))
    if len(labels) < 2:
        return np.nan, labels
    m = rf().fit(finite(Xtr), ytr)
    keep = yte.isin(labels).values
    return f1(yte[keep], m.predict(finite(Xte[keep])), labels), labels


def accuracy(fd, n=150_000):
    idx = sample_idx(fd.y, n)
    X, y = fd.X.loc[idx], fd.y.loc[idx]
    res = {}
    Xpub = X if fd.ident is None else pd.concat([X, fd.ident.loc[idx]], axis=1)
    tr, te = train_test_split(idx, test_size=0.3, stratify=y, random_state=SEED)
    res["as_published"] = _fit_score(Xpub.loc[tr], y.loc[tr], Xpub.loc[te], y.loc[te])[0]

    clean = X.assign(_y=y.values).drop_duplicates()
    ci = clean.index
    yc = y.loc[ci]
    tr, te = train_test_split(ci, test_size=0.3, stratify=yc, random_state=SEED)
    res["random_clean"] = _fit_score(X.loc[tr], yc.loc[tr], X.loc[te], yc.loc[te])[0]

    if fd.host is not None:
        h = fd.host.loc[ci]
        best = None
        rng = np.random.default_rng(SEED)
        hosts = h.unique()
        for _ in range(30):     # pick a host-disjoint split that keeps the most classes on both sides
            test_h = set(rng.choice(hosts, max(1, int(len(hosts) * 0.3)), replace=False))
            te_m = h.isin(test_h).values
            cov = len(set(yc[~te_m]) & set(yc[te_m]))
            if best is None or cov > best[0]:
                best = (cov, te_m)
        te_m = best[1]
        s, lab = _fit_score(X.loc[ci[~te_m]], yc[~te_m], X.loc[ci[te_m]], yc[te_m])
        res["host_disjoint"], res["host_disjoint_classes"] = s, len(lab)
    if fd.time is not None and fd.time.notna().mean() > 0.9:
        t = fd.time.loc[ci]
        order = t.sort_values(kind="stable").index
        rank = yc.loc[order].groupby(yc.loc[order]).cumcount() / yc.loc[order].map(yc.value_counts())
        trn, tst = order[rank.values < 0.7], order[rank.values >= 0.7]
        res["time_forward"] = _fit_score(X.loc[trn], yc.loc[trn], X.loc[tst], yc.loc[tst])[0]
    env = [v for k, v in res.items() if k in ("host_disjoint", "time_forward") and v == v]
    res["worst_honest"] = min(env + [res["random_clean"]])
    res["inflation"] = res["as_published"] - res["worst_honest"]
    return res


def audit(fd):
    findings = data_checks(fd) + extractor_checks(fd)
    s, feats = single_feature(fd)
    findings += s + confounder_checks(fd)
    acc = accuracy(fd)
    return {"dataset": fd.name, "task": fd.task, "extractor": fd.extractor, "flows": len(fd.y),
            "classes": int(fd.y.nunique()), "features": fd.X.shape[1], "notes": fd.notes,
            "findings": findings, "top_single_features": feats.head(10).round(3).to_dict(), "accuracy": acc}
