"""Task D - SHAP explainability (proposal Part A, step 6).

Random Forest trained without 'other' on the unseen-host training split; SHAP values
are computed on the unseen-host test flows (+ a sample of each other class).

Questions answered:
  * Which features drive each class decision?
  * How much of the total |SHAP| comes from ENVIRONMENT-sensitive features
    (absolute times, rates, TCP initial window, header totals) vs protocol-behaviour
    features (sizes, direction balance, flags, timing shape)?

Output: results/taskD/ (CSV tables + PNG plots)
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier

from common import CLEAN, LABEL, RATE_COLS, RESULTS, SEED, TIME_COLS, Logger, feature_cols
from features import ENV_COLS, feature_sets
from splits import unseen_host

OUT = RESULTS / "taskD"
OUT.mkdir(exist_ok=True)
log = Logger()
ENV_SENSITIVE = set(TIME_COLS) | set(RATE_COLS) | set(ENV_COLS) | {"Fwd Header Length", "Bwd Header Length"}


def shap_matrix(model, X):
    sv = shap.TreeExplainer(model).shap_values(X, check_additivity=False)
    sv = np.stack(sv, -1) if isinstance(sv, list) else sv          # (n, features, classes)
    return sv


def main():
    df = pd.read_pickle(CLEAN)
    df = df[df[LABEL] != "other"]
    sets = feature_sets(df, feature_cols(df))
    tr, te, _ = unseen_host(df)
    # explain: unseen-host test flows + 300 flows of each class from training
    ex = df.loc[te].groupby(LABEL).head(400).index.append(
        df.loc[tr].sample(frac=1, random_state=SEED).groupby(LABEL).head(300).index)
    for fs in ["cleaned (all 75)", "invariant"]:
        X = sets[fs]
        rf = RandomForestClassifier(n_estimators=60, max_depth=20, n_jobs=-1, random_state=SEED,
                                    class_weight="balanced_subsample").fit(X.loc[tr], df.loc[tr, LABEL])
        sv = shap_matrix(rf, X.loc[ex])
        classes = list(rf.classes_)
        imp = pd.DataFrame(np.abs(sv).mean(0), index=X.columns, columns=classes)
        imp["overall"] = imp.mean(1)
        imp = imp.sort_values("overall", ascending=False)
        tag = fs.split()[0]
        imp.round(5).to_csv(OUT / f"shap_importance_{tag}.csv")
        log(f"\n=== {fs}: top 12 features by mean |SHAP| ===\n" + imp.head(12).round(4).to_string())

        env = imp.index.isin(ENV_SENSITIVE)
        share = imp.loc[env, "overall"].sum() / imp["overall"].sum()
        log(f"Share of total |SHAP| from environment-sensitive features: {share:.1%}")

        # bar plot: top 15 features, stacked per class
        top = imp.head(15).drop(columns="overall")[::-1]
        fig, ax = plt.subplots(figsize=(8, 5.5))
        left = np.zeros(len(top))
        colors = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7"]
        for i, c in enumerate(top.columns):
            ax.barh(top.index, top[c], left=left, label=c, color=colors[i % 5])
            left += top[c].values
        for lbl in ax.get_yticklabels():
            if lbl.get_text() in ENV_SENSITIVE:
                lbl.set_color("#D55E00")
        ax.set_xlabel("mean |SHAP value| (summed over classes)")
        ax.set_title(f"What the Random Forest relies on ({fs})\nred labels = environment-sensitive features")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        fig.tight_layout()
        fig.savefig(OUT / f"shap_bar_{tag}.png", dpi=300)
        plt.close(fig)

        # beeswarm for HTTPS (the class that suffers most on unseen hosts)
        k = classes.index("HTTPS")
        plt.figure()
        shap.summary_plot(sv[:, :, k], X.loc[ex], max_display=12, show=False)
        plt.title(f"SHAP for class HTTPS ({fs})")
        plt.tight_layout()
        plt.savefig(OUT / f"shap_beeswarm_HTTPS_{tag}.png", dpi=300)
        plt.close("all")
    log.save(OUT / "taskD_report.txt")


if __name__ == "__main__":
    main()
