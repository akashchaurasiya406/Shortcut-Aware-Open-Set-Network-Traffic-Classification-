"""Part B - RobustFlow (v2): a shortcut-aware flow classifier, compared with the standard approach.

Standard (what most papers do)
  Random Forest on all released numeric columns (incl. source/destination ports, protocol).

RobustFlow building blocks (every step is fitted on TRAINING data only)
  R1 clean      : deduplicate training flows; drop IPs, ports, protocol, timestamps
  W  weights    : tempered environment balancing - each (class, host/session) group gets
                  weight size^-0.5 (small hosts pooled), so one capture machine cannot define a class
  P  service port: re-add ONE port feature with protocol meaning: the server-side port
                  min(src, dst), with ephemeral ports (>= 49152) collapsed to one value
  log1p transform of heavy-tailed non-negative features (always)
  select        : choose among {R1, R1+W, R1+P, R1+W+P} by held-out-host validation INSIDE the
                  training data (3 repeats), never looking at the test set

Evaluation: identical honest test sets for every variant: random_clean, host_disjoint, time_forward.
Output: results/robustflow/
"""
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from .datasets import ADAPTERS, ROOT

OUT = ROOT / "results" / "robustflow"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42


def finite(X):
    return X.replace([np.inf, -np.inf], np.nan).fillna(0)


def macro_f1(y, p, labels):
    return f1_score(y, p, labels=labels, average="macro", zero_division=0)


def service_port(ident):
    """Server-side port: the smaller of the two ports; ephemeral range collapsed."""
    if ident is None:
        return None
    cols = [c for c in ident.columns if "port" in c.lower()]
    if len(cols) < 2:
        return None
    p = ident[cols].min(axis=1)
    return p.where(p < 49152, 49152).rename("service_port")


def honest_splits(fd, n=150_000, seed=SEED):
    y = fd.y
    if len(y) > n:
        y = y.sample(frac=1, random_state=seed).groupby(y).head(n // y.nunique())
    clean = fd.X.loc[y.index].assign(_y=y.values).drop_duplicates()
    ci = clean.index
    yc = fd.y.loc[ci]
    splits = {}
    tr, te = train_test_split(ci, test_size=0.3, stratify=yc, random_state=seed)
    splits["random_clean"] = (tr, te)
    if fd.host is not None:
        h = fd.host.loc[ci]
        rng = np.random.default_rng(seed)
        hosts, best = h.unique(), None
        for _ in range(40):
            test_h = set(rng.choice(hosts, max(1, int(len(hosts) * 0.3)), replace=False))
            m = h.isin(test_h).values
            cov = len(set(yc[~m]) & set(yc[m]))
            if best is None or cov > best[0]:
                best = (cov, m)
        splits["host_disjoint"] = (ci[~best[1]], ci[best[1]])
    if fd.time is not None and fd.time.notna().mean() > 0.9:
        order = fd.time.loc[ci].sort_values(kind="stable").index
        yo = yc.loc[order]
        rank = yo.groupby(yo).cumcount() / yo.map(yo.value_counts())
        splits["time_forward"] = (order[rank.values < 0.7], order[rank.values >= 0.7])
    return splits


def env_weights(y, env, alpha=0.5, min_group=20):
    e = pd.Series(env.values, index=y.index).astype(str)
    sizes = e.groupby([y.values, e.values]).transform("size")
    e = e.where(sizes >= min_group, "_small_")
    g = pd.Series(list(zip(y, e)), index=y.index)
    w = g.map(g.value_counts()).astype(float) ** (-alpha)
    w = w / w.groupby(y.values).transform("sum") * y.map(y.value_counts()).astype(float)
    return (w / w.mean()).values


class RobustFlow:
    def __init__(self, weights=False, port=False, drop_cols=()):
        self.weights, self.port, self.drop_cols = weights, port, tuple(drop_cols)

    def _frame(self, X, sport):
        X = X.drop(columns=[c for c in self.drop_cols if c in X])
        if self.port and sport is not None:
            X = X.assign(service_port=sport.loc[X.index].values)
        return X

    def fit(self, X, y, env=None, sport=None):
        X = self._frame(X, sport)
        keep = ~X.assign(_y=y.values).duplicated()
        X, y = X[keep.values], y[keep.values]
        env = env.loc[X.index] if env is not None else None
        self.cols = [c for c in X.columns if X[c].nunique() > 1]
        self.log_cols = [c for c in self.cols if c != "service_port" and (X[c] >= 0).all() and X[c].max() > 1000]
        w = env_weights(y, env) if (self.weights and env is not None) else None
        self.m = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED,
                                        class_weight=None if w is not None else "balanced_subsample")
        self.m.fit(self._tx(X), y, sample_weight=w)
        return self

    def _tx(self, X):
        Z = finite(X[self.cols]).copy()
        for c in self.log_cols:
            Z[c] = np.log1p(Z[c].clip(lower=0))
        return Z

    def predict(self, X, sport=None):
        return self.m.predict(self._tx(self._frame(X, sport)))


CANDIDATES = {"R1": {}, "R1+W": dict(weights=True), "R1+P": dict(port=True), "R1+W+P": dict(weights=True, port=True)}


class RobustFlowSelect:
    """Choose a variant by held-out-host validation inside the training data (3 repeats)."""

    def __init__(self, drop_cols=()):
        self.drop_cols = drop_cols

    def fit(self, X, y, env=None, sport=None):
        cands = {k: v for k, v in CANDIDATES.items() if not (v.get("port") and sport is None)}
        scores = {k: [] for k in cands}
        if env is not None and env.nunique() >= 4:
            hosts = env.unique()
            for r in range(3):
                rng = np.random.default_rng(SEED + r)
                vm = env.isin(set(rng.choice(hosts, max(1, int(len(hosts) * 0.25)), replace=False))).values
                labels = sorted(set(y[~vm]) & set(y[vm]))
                if len(labels) < 2:
                    continue
                keep = y[vm].isin(labels).values
                for k, kw in cands.items():
                    m = RobustFlow(drop_cols=self.drop_cols, **kw).fit(X[~vm], y[~vm], env[~vm], sport)
                    scores[k].append(macro_f1(y[vm][keep], m.predict(X[vm][keep], sport), labels))
        self.inner = {k: float(np.mean(v)) for k, v in scores.items() if v}
        self.choice = max(self.inner, key=self.inner.get) if self.inner else "R1"
        self.model = RobustFlow(drop_cols=self.drop_cols, **cands[self.choice]).fit(X, y, env, sport)
        return self

    def predict(self, X, sport=None):
        return self.model.predict(X, sport)


VARIANTS = ["standard", "R1", "R1+W", "R1+P", "R1+W+P", "select"]


def run(name, drop_cols=(), tag=""):
    fd = ADAPTERS[name]()
    splits = honest_splits(fd)
    env_all = fd.host if fd.host is not None else (fd.time.dt.strftime("%Y-%m-%d") if fd.time is not None else None)
    sport = service_port(fd.ident)
    Xpub = fd.X if fd.ident is None else pd.concat([fd.X, fd.ident], axis=1)
    Xpub = Xpub.drop(columns=[c for c in drop_cols if c in Xpub])
    rows = []
    for split, (tr, te) in splits.items():
        labels = sorted(set(fd.y.loc[tr]) & set(fd.y.loc[te]))
        te = te[fd.y.loc[te].isin(labels).values]
        yte = fd.y.loc[te]
        env = env_all.loc[tr] if env_all is not None else None
        for v in VARIANTS:
            info = ""
            if v == "standard":
                m = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED,
                                           class_weight="balanced_subsample").fit(finite(Xpub.loc[tr]), fd.y.loc[tr])
                p = m.predict(finite(Xpub.loc[te]))
            elif v == "select":
                m = RobustFlowSelect(drop_cols).fit(fd.X.loc[tr], fd.y.loc[tr], env, sport)
                p = m.predict(fd.X.loc[te], sport)
                info = f"{m.choice} ({', '.join(f'{k} {s:.3f}' for k, s in m.inner.items())})"
            else:
                if CANDIDATES[v].get("port") and sport is None:
                    continue
                m = RobustFlow(drop_cols=drop_cols, **CANDIDATES[v]).fit(fd.X.loc[tr], fd.y.loc[tr], env, sport)
                p = m.predict(fd.X.loc[te], sport)
            rows.append({"id": name + tag, "dataset": fd.name, "task": fd.task + tag, "split": split, "variant": v,
                         "macro_f1": macro_f1(yte, p, labels), "bal_acc": balanced_accuracy_score(yte, p),
                         "classes": len(labels), "info": info})
        cur = [r for r in rows if r["split"] == split]
        print(f"  {name}{tag} {split}: " + ", ".join(f"{r['variant']}={r['macro_f1']:.3f}" for r in cur)
              + f"  | select -> {cur[-1]['info']}", flush=True)
    return rows


def summarise():
    res = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("res_*.csv"))], ignore_index=True)
    piv = res.pivot_table(index=["dataset", "task", "split"], columns="variant", values="macro_f1")
    piv = piv[[v for v in VARIANTS if v in piv]]
    piv["select - standard"] = piv["select"] - piv["standard"]
    piv.round(3).to_csv(OUT / "summary.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(piv.round(3).to_string())


def main(names):
    for n in names:
        try:
            pd.DataFrame(run(n)).to_csv(OUT / f"res_{n}.csv", index=False)
        except Exception as e:
            print(f"[{n}] FAILED {e!r}", flush=True)
    if "vnat" in names:   # first-N-packet ablation
        first = [f"first_{i}" for i in range(10)]
        pd.DataFrame(run("vnat", drop_cols=first, tag=" [no first-10 packets]")).to_csv(OUT / "res_vnat_nofirst.csv", index=False)
    summarise()


if __name__ == "__main__":
    main(sys.argv[1:] or ["own", "darknet_cat", "darknet_app", "doh_l1", "doh_l2", "tor_a", "tor_b", "iscx_vpn", "vnat"])
