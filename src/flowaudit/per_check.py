"""Per-check effect: apply the fix for each FlowAudit check one after another (cumulatively, D1 -> C3)
and record how the Random Forest's macro-F1 changes after every step, on every dataset.

Start ("baseline") = the as-published setup: all rows, all features + ports/protocol, random 70/30 split.
After each fix two scores are measured:
  random_f1 : random stratified 70/30 split (what papers report)
  honest_f1 : unseen-host split if hosts are known, else time-forward split, else not testable
Fixes (each applied on top of the previous ones):
  D1 drop exact duplicate rows                    D2 drop rows whose features carry more than one label
  D3 replace NaN/inf by 0 and negative times by 0 D4 drop constant columns
  E1 zero the Idle features of rows where Idle > Flow Duration (timestamp bug)
  E2 convert rows recorded in microseconds to seconds (mixed time units)
  S1 drop features that alone reach macro-F1 > 0.90 (single-feature shortcut)
  S2 drop identifier columns (ports, protocol)
  C1 weight each (class, host) group by size^-0.5  C2 weight each (class, day) group by size^-0.5
  C3 log1p of heavy-tailed non-negative features (reduces machine-speed fingerprint)
A check that does not apply to a dataset (no columns / no hosts / no timestamps) is recorded as "skipped".
Usage (from Work/): python -m src.flowaudit.per_check [name ...]
Output: results/flowaudit/per_check_effect.csv, and the same table appended below report_card.csv
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.tree import DecisionTreeClassifier

from .audit import SEED, f1, finite, rf
from .datasets import ADAPTERS, ROOT

OUT = ROOT / "results" / "flowaudit"
N = 60_000                      # flows per dataset (stratified sample, keeps the run under an hour)
TIME_WORDS = ("duration", "iat", "idle", "active", "time")
ORDER = ["D1", "D2", "D3", "D4", "E1", "E2", "S1", "S2", "C1", "C2", "C3"]
NAMES = {"D1": "Exact duplicates removed", "D2": "Conflicting duplicates removed", "D3": "Invalid values cleaned",
         "D4": "Constant columns dropped", "E1": "Idle timestamp bug zeroed", "E2": "Time units unified",
         "S1": "Single-feature shortcuts dropped", "S2": "Ports/protocol dropped", "C1": "Host weighting",
         "C2": "Day weighting", "C3": "log1p (speed fingerprint)"}


def stratified(y, n):
    if len(y) <= n:
        return y.index
    parts = [y[y == c].sample(min(k, max(50, int(n * k / len(y)))), random_state=SEED) for c, k in y.value_counts().items()]
    return pd.concat(parts).index


def group_weights(y, env, alpha=0.5, min_group=20):
    e = pd.Series(np.asarray(env), index=y.index).astype(str)
    size = e.groupby([y.values, e.values]).transform("size")
    e = e.where(size >= min_group, "_small_")
    g = pd.Series(list(zip(y, e)), index=y.index)
    w = g.map(g.value_counts()).astype(float) ** (-alpha)
    w = w / w.groupby(y.values).transform("sum") * y.map(y.value_counts()).astype(float)
    return w / w.mean()


class State:
    """The data as it stands after the fixes applied so far."""

    def __init__(self, fd):
        idx = stratified(fd.y, N)
        self.X = fd.X.loc[idx].astype(float)
        self.ident = None if fd.ident is None else fd.ident.loc[idx].copy()
        self.y = fd.y.loc[idx].copy()
        self.host = None if fd.host is None else fd.host.loc[idx].astype(str)
        self.time = None if fd.time is None else fd.time.loc[idx]
        self.weight = pd.Series(1.0, index=idx)
        self.log = False

    def keep(self, mask):
        for a in ("X", "ident", "y", "host", "time", "weight"):
            v = getattr(self, a)
            if v is not None:
                setattr(self, a, v[mask.values] if hasattr(mask, "values") else v[mask])

    def features(self):
        Z = self.X if self.ident is None else pd.concat([self.X, self.ident], axis=1)
        Z = finite(Z)
        if self.log:
            nonneg = [c for c in Z.columns if (Z[c] >= 0).all() and Z[c].max() > 100]
            Z = Z.copy()
            Z[nonneg] = np.log1p(Z[nonneg])
        return Z


# ---------------------------------------------------------------- fixes (return a note, or None if not applicable)
def fix_D1(s):
    m = ~s.X.assign(_y=s.y.values).duplicated()
    s.keep(m)
    return f"{(~m).sum():,} rows removed"


def fix_D2(s):
    key = pd.util.hash_pandas_object(s.X, index=False)
    n_lab = s.y.groupby(key.values).transform("nunique")
    m = n_lab <= 1
    s.keep(m)
    return f"{(~m).sum():,} rows removed"


def fix_D3(s):
    X = s.X.replace([np.inf, -np.inf], np.nan)
    bad = int(X.isna().sum().sum())
    X = X.fillna(0)
    neg = 0
    for c in X.columns:
        if any(k in c.lower() for k in TIME_WORDS):
            neg += int((X[c] < 0).sum())
            X[c] = X[c].clip(lower=0)
    s.X = X
    return f"{bad:,} NaN/inf cells and {neg:,} negative times set to 0"


def fix_D4(s):
    const = [c for c in s.X.columns if s.X[c].nunique(dropna=False) <= 1]
    s.X = s.X.drop(columns=const)
    return f"{len(const)} columns dropped"


def fix_E1(s):
    if not {"Idle Max", "Flow Duration"} <= set(s.X.columns):
        return None
    bad = s.X["Idle Max"] > s.X["Flow Duration"] * 1.01 + 1e-6
    idle = [c for c in s.X.columns if c.lower().startswith("idle")]
    s.X.loc[bad, idle] = 0
    return f"{bad.mean():.1%} of rows fixed"


def fix_E2(s):
    cols = {"Flow Packets/s", "Flow Duration", "Total Fwd Packet", "Total Bwd packets"}
    if not cols <= set(s.X.columns):
        return None
    n = s.X["Total Fwd Packet"] + s.X["Total Bwd packets"]
    lr = np.log10((s.X["Flow Packets/s"] * s.X["Flow Duration"] / n).where(lambda r: r > 0))
    us = (lr - 6).abs() < 1
    sec = lr.abs() < 1
    if min(us.mean(), sec.mean()) < 0.02:
        return "units already consistent (no change)"
    tcols = [c for c in s.X.columns if any(k in c.lower() for k in ("duration", "iat", "idle", "active"))]
    s.X.loc[us, tcols] = s.X.loc[us, tcols] / 1e6
    return f"{us.mean():.1%} of rows converted from µs to s"


def fix_S1(s):
    idx = stratified(s.y, 15_000)
    cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
    Z = finite(s.X.loc[idx])
    drop = []
    for c in Z.columns:
        p = cross_val_predict(DecisionTreeClassifier(max_depth=4, random_state=SEED), Z[[c]], s.y.loc[idx], cv=cv)
        if f1(s.y.loc[idx], p) > 0.90:
            drop.append(c)
    s.X = s.X.drop(columns=drop)
    return f"{len(drop)} dropped: {', '.join(drop[:4])}" if drop else "no feature above 0.90 (no change)"


def fix_S2(s):
    if s.ident is None:
        return None
    cols = list(s.ident.columns)
    s.ident = None
    return "dropped " + ", ".join(cols)


def fix_C1(s):
    if s.host is None:
        return None
    s.weight = s.weight * group_weights(s.y, s.host)
    return f"{s.host.nunique():,} hosts"


def fix_C2(s):
    if s.time is None or s.time.notna().mean() < 0.9:
        return None
    s.weight = s.weight * group_weights(s.y, s.time.dt.strftime("%Y-%m-%d").fillna("NA"))
    return f"{s.time.dt.date.nunique()} days"


def fix_C3(s):
    s.log = True
    return "log1p on heavy-tailed features"


FIXES = {c: globals()[f"fix_{c}"] for c in ORDER}


# ---------------------------------------------------------------- evaluation
def fit_score(s, tr, te):
    labels = sorted(set(s.y.loc[tr]) & set(s.y.loc[te]))
    if len(labels) < 2:
        return np.nan
    Z = s.features()
    m = rf().fit(Z.loc[tr], s.y.loc[tr], sample_weight=s.weight.loc[tr].values)
    keep = s.y.loc[te].isin(labels).values
    return f1(s.y.loc[te][keep], m.predict(Z.loc[te][keep]), labels)


def evaluate(s, test_hosts):
    idx = s.y.index
    tr, te = train_test_split(idx, test_size=0.3, stratify=s.y, random_state=SEED)
    rnd = fit_score(s, tr, te)
    if test_hosts is not None:
        m = s.host.isin(test_hosts).values
        hon, kind = fit_score(s, idx[~m], idx[m]), "unseen host"
    elif s.time is not None and s.time.notna().mean() > 0.9:
        order = s.time.sort_values(kind="stable").index
        yo = s.y.loc[order]
        rank = yo.groupby(yo).cumcount() / yo.map(yo.value_counts())
        hon, kind = fit_score(s, order[rank.values < 0.7], order[rank.values >= 0.7]), "later traffic"
    else:
        hon, kind = np.nan, "not testable"
    return rnd, hon, kind


def pick_test_hosts(s):
    if s.host is None:
        return None
    rng, best = np.random.default_rng(SEED), None
    hosts = s.host.unique()
    for _ in range(30):
        th = set(rng.choice(hosts, max(1, int(len(hosts) * 0.3)), replace=False))
        m = s.host.isin(th).values
        cov = len(set(s.y[~m]) & set(s.y[m]))
        if best is None or cov > best[0]:
            best = (cov, th)
    return best[1]


def run(name):
    fd = ADAPTERS[name]()
    s = State(fd)
    test_hosts = pick_test_hosts(s)
    rows = []
    r0, h0, kind = evaluate(s, test_hosts)
    rows.append({"id": name, "dataset": fd.name, "task": fd.task, "step": "baseline", "fix": "as published (nothing removed)",
                 "note": f"{len(s.y):,} flows sampled", "random_f1": r0, "honest_f1": h0, "honest_test": kind,
                 "random_change": np.nan, "honest_change": np.nan})
    prev_r, prev_h = r0, h0
    for c in ORDER:
        note = FIXES[c](s)
        if note is None:
            rows.append({"id": name, "dataset": fd.name, "task": fd.task, "step": c, "fix": NAMES[c],
                         "note": "skipped (not applicable to this dataset)", "random_f1": prev_r, "honest_f1": prev_h,
                         "honest_test": kind, "random_change": 0.0, "honest_change": 0.0})
            continue
        r, h, kind = evaluate(s, test_hosts)
        rows.append({"id": name, "dataset": fd.name, "task": fd.task, "step": c, "fix": NAMES[c], "note": note,
                     "random_f1": r, "honest_f1": h, "honest_test": kind,
                     "random_change": r - prev_r, "honest_change": (h - prev_h) if h == h and prev_h == prev_h else np.nan})
        prev_r, prev_h = r, h
        print(f"  [{name}] {c} {NAMES[c]:<32} random {r:.3f}  honest {h:.3f}  ({note})", flush=True)
    return rows


def write(all_rows):
    tab = pd.DataFrame(all_rows)
    for c in ("random_f1", "honest_f1", "random_change", "honest_change"):
        tab[c] = tab[c].round(3)
    try:
        tab.to_csv(OUT / "per_check_effect.csv", index=False)
    except PermissionError:
        tab.to_csv(OUT / "per_check_effect_new.csv", index=False)
    # append below the existing report card (first block of report_card.csv is kept as it is)
    card = OUT / "report_card.csv"
    lines = card.read_text(encoding="utf-8").splitlines()
    first = []
    for ln in lines:
        if not ln.strip():
            break
        first.append(ln)
    block = tab.to_csv(index=False).strip().splitlines()
    title = ("PER-CHECK EFFECT: macro-F1 of the Random Forest after each fix is applied on top of the previous ones "
             "(change = difference from the step above; skipped = check not applicable)")
    text = "\n".join(first) + "\n\n" + f'"{title}"\n' + "\n".join(block) + "\n"
    try:
        card.write_text(text, encoding="utf-8")
        print("written", OUT / "per_check_effect.csv", "and appended to", card)
    except PermissionError:   # file open in Excel: keep the result in a side file instead
        try:
            (OUT / "report_card_with_per_check.csv").write_text(text, encoding="utf-8")
            print("report_card.csv is open in another program; wrote report_card_with_per_check.csv instead")
        except PermissionError:
            print("report_card.csv and the side file are both open; table kept in per_check_effect.csv only")


def main(names):
    rows = []
    old = OUT / "per_check_effect.csv"
    if old.exists():   # keep results of datasets not rerun now
        prev = pd.read_csv(old)
        rows = prev[~prev["id"].isin(names)].to_dict("records")
    for n in names:
        t = time.time()
        try:
            rows += run(n)
        except Exception as e:
            print(f"[{n}] FAILED: {e!r}", flush=True)
        print(f"[{n}] done in {time.time() - t:.0f}s", flush=True)
        write(rows)


if __name__ == "__main__":
    main(sys.argv[1:] or ["darknet_cat", "darknet_app", "doh_l1", "doh_l2", "tor_a", "tor_b", "iscx_vpn", "vnat", "own"])
