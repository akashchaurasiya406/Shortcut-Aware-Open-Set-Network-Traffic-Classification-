"""Phase 3 - Honest benchmark (objective O2, RQ1).

Trains the same Random Forest on the cleaned flow features under four splits and
reports per-class recall and the shortcut gap = random-split score - environment-split
score.  Only classes present in a split's test set are scored for that split.

Output: results/phase3/
"""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, recall_score

from common import LABEL, SEED, Logger, feature_cols, finite, load_clean, results_dir
from splits import ALL_SPLITS

OUT = results_dir("phase3")


def evaluate(df, feats, split_fn, model_fn):
    tr, te, desc = split_fn(df)
    m = model_fn().fit(finite(df.loc[tr, feats]), df.loc[tr, LABEL])
    y, p = df.loc[te, LABEL], m.predict(finite(df.loc[te, feats]))
    classes = sorted(y.unique())
    rec = pd.Series(recall_score(y, p, labels=classes, average=None), index=classes)
    return desc, len(tr), len(te), rec, y, p


def run(df, feats, model_fn, log, tag):
    rows, cms = {}, []
    for fn in ALL_SPLITS:
        desc, ntr, nte, rec, y, p = evaluate(df, feats, fn, model_fn)
        rows[fn.__name__] = rec
        log(f"\n[{tag}] {desc}: train {ntr:,} / test {nte:,} flows")
        log("  recall per class: " + ", ".join(f"{k}={v:.3f}" for k, v in rec.items())
            + f"   | mean recall = {rec.mean():.3f}")
        labels = sorted(df[LABEL].unique())
        cm = pd.DataFrame(confusion_matrix(y, p, labels=labels), index=labels, columns=labels)
        cms.append(f"== {tag} / {desc} ==\n{cm.loc[sorted(y.unique())].to_string()}\n")
    table = pd.DataFrame(rows)
    gap = pd.DataFrame({s: table["random_split"] - table[s] for s in table.columns if s != "random_split"})
    return table, gap, cms


def main():
    log = Logger()
    df = load_clean()
    feats = feature_cols(df)
    rf = lambda: RandomForestClassifier(200, n_jobs=-1, random_state=SEED)
    table, gap, cms = run(df, feats, rf, log, "RF, cleaned features")
    table.round(4).to_csv(OUT / "recall_by_split.csv")
    gap.round(4).to_csv(OUT / "shortcut_gap.csv")
    (OUT / "confusion_matrices.txt").write_text("\n".join(cms), encoding="utf-8")
    log("\nRecall per class and split (NaN = class not in that test set):\n" + table.round(3).to_string())
    log("\nShortcut gap (random recall - environment recall):\n" + gap.round(3).to_string())
    log.save(OUT / "phase3_report.txt")


if __name__ == "__main__":
    main()
