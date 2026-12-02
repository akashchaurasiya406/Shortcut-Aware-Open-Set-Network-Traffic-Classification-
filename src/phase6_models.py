"""Phases 5+6 - Compare feature sets and lightweight models under all splits (O3, RQ2).

Feature sets : cleaned (all 75) | cleaned - init window | invariant (features.py)
Models       : Random Forest, HistGradientBoosting (LightGBM-style), k-NN, small MLP
Splits       : random, time-forward, unseen host, unseen day  (splits.py)
Metric       : mean per-class recall on the classes present in each test set.

Explainability: permutation importance of the RF on the unseen-host test set,
so we see which features carry the decision on a new host.
(SHAP will be added once the package installs; permutation importance answers
the same question - what the model relies on - without extra dependencies.)

Output: results/phase6/
"""
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import recall_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

from common import LABEL, SEED, Logger, feature_cols, load_clean, results_dir
from features import feature_sets
from splits import ALL_SPLITS, unseen_host

OUT = results_dir("phase6")
MAX_TRAIN_SLOW = 40_000      # k-NN and MLP are trained on a stratified subsample

MODELS = {
    "RF": (lambda: RandomForestClassifier(200, n_jobs=-1, random_state=SEED), False),
    "HistGB": (lambda: HistGradientBoostingClassifier(max_iter=300, random_state=SEED), False),
    "kNN": (lambda: make_pipeline(QuantileTransformer(output_distribution="normal", random_state=SEED),
                                  KNeighborsClassifier(5, n_jobs=-1)), True),
    "MLP": (lambda: make_pipeline(QuantileTransformer(output_distribution="normal", random_state=SEED),
                                  MLPClassifier((128, 64), max_iter=60, early_stopping=True,
                                                random_state=SEED)), True),
}


def subsample(idx, y, n):
    if len(idx) <= n:
        return idx
    s = y.loc[idx].sample(frac=1, random_state=SEED)
    per = n // s.nunique()
    return s.groupby(s).head(per).index


def main():
    log = Logger()
    df = load_clean()
    y = df[LABEL]
    sets = feature_sets(df, feature_cols(df))
    splits = {fn.__name__: fn(df) for fn in ALL_SPLITS}
    rows = []
    for fs_name, X in sets.items():
        for m_name, (make, slow) in MODELS.items():
            for sp_name, (tr, te, _) in splits.items():
                tr_ = subsample(tr, y, MAX_TRAIN_SLOW) if slow else tr
                model = make().fit(X.loc[tr_], y.loc[tr_])
                pred = model.predict(X.loc[te])
                classes = sorted(y.loc[te].unique())
                rec = recall_score(y.loc[te], pred, labels=classes, average=None)
                row = {"features": fs_name, "n_feat": X.shape[1], "model": m_name, "split": sp_name,
                       "mean_recall": rec.mean(), **dict(zip(classes, rec))}
                rows.append(row)
                log(f"{fs_name:22s} {m_name:7s} {sp_name:13s} mean recall {rec.mean():.4f}  "
                    + " ".join(f"{c}={r:.3f}" for c, r in zip(classes, rec)))
    res = pd.DataFrame(rows)
    res.round(4).to_csv(OUT / "all_results.csv", index=False)

    pivot = res.pivot_table(index=["features", "model"], columns="split", values="mean_recall")
    pivot = pivot[[fn.__name__ for fn in ALL_SPLITS]]
    pivot["worst_env_split"] = pivot.drop(columns="random_split").min(axis=1)
    pivot.round(4).to_csv(OUT / "summary.csv")
    log("\nMean per-class recall by feature set, model and split:\n" + pivot.round(3).to_string())

    hosts = res[res.split == "unseen_host"].pivot_table(index=["features", "model"],
                                                        values=[c for c in ["HTTPS", "SSH", "FTP", "other"] if c in res])
    log("\nUnseen-host recall per class:\n" + hosts.round(3).to_string())

    # explainability on the hardest split
    tr, te, _ = splits["unseen_host"]
    for fs_name in ["cleaned (all 75)", "invariant"]:
        X = sets[fs_name]
        rf = MODELS["RF"][0]().fit(X.loc[tr], y.loc[tr])
        te_s = subsample(te, y, 8000)
        pi = permutation_importance(rf, X.loc[te_s], y.loc[te_s], n_repeats=5,
                                    random_state=SEED, n_jobs=-1, scoring="balanced_accuracy")
        imp = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)
        imp.round(4).to_csv(OUT / f"perm_importance_{fs_name.split()[0]}.csv")
        log(f"\nTop 12 features on unseen hosts, RF + {fs_name} (drop in balanced accuracy):\n"
            + imp.head(12).round(4).to_string())

    log.save(OUT / "phase6_report.txt")


if __name__ == "__main__":
    main()
