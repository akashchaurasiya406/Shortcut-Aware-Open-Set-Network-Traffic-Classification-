"""Phase 2 - Model-independent shortcut audit (objective O1, RQ1).

 A. Single-feature predictability: a depth-4 tree on each feature alone.
    Chance macro-F1 for 6 classes is about 0.17; anything far above is flagged.
 B. Label vs confounders: normalised mutual information between the label and
    source host, destination port, capture day and time unit.
 C. Confounder predictor: inside each class that has more than one host / day /
    unit, can the flow features tell those environments apart?  If yes, the
    features carry environment information a model can exploit.
 D. Identifier ablation: Random Forest with and without ports/IPs, on raw (uncleaned)
    and cleaned data.

Output: results/phase2/
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import normalized_mutual_info_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.tree import DecisionTreeClassifier

from common import LABEL, SEED, Logger, feature_cols, finite, load_clean, macro_f1, results_dir

OUT = results_dir("phase2")
log = Logger()
CV = StratifiedKFold(3, shuffle=True, random_state=SEED)


def sample(df, n=60_000, by=LABEL):
    return df.sample(frac=1, random_state=SEED).groupby(by).head(n // df[by].nunique())


def single_feature(df, feats):
    s = sample(df)
    y = s[LABEL]
    rows = []
    for f in feats:
        X = finite(s[[f]])
        pred = cross_val_predict(DecisionTreeClassifier(max_depth=4, random_state=SEED), X, y, cv=CV)
        rows.append((f, macro_f1(y, pred)))
    return pd.DataFrame(rows, columns=["feature", "macro_f1"]).sort_values("macro_f1", ascending=False)


def confounder_predictor(df, feats):
    rows = []
    for cls, g in df.groupby(LABEL):
        for meta in ["meta_host", "meta_day", "meta_unit"]:
            vc = g[meta].value_counts()
            keep = vc[vc >= 100].index          # environments with enough flows
            if len(keep) < 2:
                continue
            h = g[g[meta].isin(keep)]
            h = h.sample(frac=1, random_state=SEED).groupby(meta).head(5000)
            pred = cross_val_predict(RandomForestClassifier(100, n_jobs=-1, random_state=SEED),
                                     finite(h[feats]), h[meta], cv=CV)
            rows.append((cls, meta, len(keep), round(1 / len(keep), 3), round(macro_f1(h[meta], pred), 4)))
    return pd.DataFrame(rows, columns=["class", "confounder", "n_groups", "chance_f1", "macro_f1"])


def rf_score(df, feats):
    tr, te = train_test_split(df, test_size=0.3, stratify=df[LABEL], random_state=SEED)
    rf = RandomForestClassifier(100, n_jobs=-1, random_state=SEED).fit(finite(tr[feats]), tr[LABEL])
    return macro_f1(te[LABEL], rf.predict(finite(te[feats])))


def main():
    df = load_clean()
    feats = feature_cols(df)
    log(f"{len(df):,} flows, {len(feats)} candidate features\n")

    # A
    sf = single_feature(df, feats + ["Dst Port", "Src Port"])
    sf.to_csv(OUT / "single_feature_f1.csv", index=False)
    log("A. Single-feature macro-F1 (chance ~0.17). Top 20:\n" + sf.head(20).to_string(index=False))
    flagged = sf[(sf.macro_f1 >= 0.80) & sf.feature.isin(feats)].feature.tolist()
    log(f"\nFeatures with single-feature macro-F1 >= 0.80 ({len(flagged)}): {flagged}")
    pd.Series(flagged, name="feature").to_csv(OUT / "flagged_features.csv", index=False)

    # B
    log("\nB. Normalised mutual information between label and confounder (1 = label fully determined):")
    for c in ["meta_host", "Dst Port", "meta_day", "meta_unit"]:
        log(f"  {c:10s} NMI = {normalized_mutual_info_score(df[LABEL], df[c].astype(str)):.3f}")
    log("\nTime unit is part of the capture:\n" + pd.crosstab(df[LABEL], [df.meta_unit]).to_string())
    for cls in ["FTP", "SSH"]:
        g = df[df[LABEL] == cls]
        log(f"\n{cls}: unit by top source hosts\n" +
            pd.crosstab(g.meta_host, g.meta_unit).sort_values("s", ascending=False).head(5).to_string())

    # C
    cp = confounder_predictor(df, feats)
    cp.to_csv(OUT / "confounder_predictor.csv", index=False)
    log("\nC. Can features identify the environment inside one class? (macro-F1 vs chance)\n" + cp.to_string(index=False))

    # D
    raw = pd.read_csv(__import__("common").RAW, low_memory=False)
    raw = raw.drop_duplicates()
    raw = raw[~raw[LABEL].isin(__import__("common").EXCLUDED)]
    raw_feats = [c for c in raw.select_dtypes("number").columns if c not in ("Src Port", "Dst Port", "Protocol")]
    abl = [
        ("raw, with ports+protocol", rf_score(raw, raw_feats + ["Src Port", "Dst Port", "Protocol"])),
        ("raw, no IP/port/time", rf_score(raw, raw_feats)),
        ("clean, no IP/port/time", rf_score(df, feats)),
        ("clean, flagged features removed", rf_score(df, [f for f in feats if f not in flagged])),
    ]
    log("\nD. Random Forest, 70/30 random split:")
    for name, s in abl:
        log(f"  {name:35s} macro-F1 = {s:.4f}")
    pd.DataFrame(abl, columns=["setting", "macro_f1"]).to_csv(OUT / "rf_ablation.csv", index=False)

    log.save(OUT / "phase2_report.txt")


if __name__ == "__main__":
    main()
