"""Phase 3 (cross-dataset part) + Phase 7 on real unknown traffic + Phase 9.

 1. Ours -> Darknet2020 : train on all of our cleaned data, test on Darknet flows
    mapped to our classes. Recall per class, for each feature set and model.
 2. Darknet2020 -> ours : the reverse direction, on the classes both datasets share.
 3. Extraction-tool shift: train on ours using only the 6 features DoHLyzer also
    computes, test on DoHBrw-2020 (all flows are HTTPS).
 4. Open-set across datasets (Phase 9): models trained on ours, Darknet Tor traffic
    as the unknown class vs Darknet known-class flows. AUROC per rejection score.

Output: results/phase3b/
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import QuantileTransformer

from common import LABEL, SEED, Logger, feature_cols, load_clean, results_dir
from external import DOH_MAP, load_darknet, load_doh
from features import feature_sets

OUT = results_dir("phase3b")
log = Logger()

MODELS = {
    "RF": lambda: RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED,
                                         class_weight="balanced_subsample"),
    "HistGB": lambda: HistGradientBoostingClassifier(max_iter=300, random_state=SEED,
                                                     class_weight="balanced"),
}


def recalls(y, p, classes):
    return dict(zip(classes, recall_score(y, p, labels=classes, average=None)))


def confusion_line(y, p, cls):
    vc = pd.Series(p[(y == cls).values]).value_counts(normalize=True).head(3)
    return ", ".join(f"{k} {v:.0%}" for k, v in vc.items())


def main():
    ours = load_clean()
    dk = load_darknet()
    log("Darknet2020 flows mapped to our classes:\n" + dk[LABEL].value_counts().to_string())
    known_dk = dk[dk[LABEL] != "Tor"]
    cols = feature_cols(ours)
    fs_ours = feature_sets(ours, cols)
    fs_dk = feature_sets(dk, cols)

    # 1 + 2
    rows = []
    for fs in fs_ours:
        Xo, Xd = fs_ours[fs], fs_dk[fs].loc[known_dk.index]
        for m in MODELS:
            # ours -> darknet
            model = MODELS[m]().fit(Xo, ours[LABEL])
            p = model.predict(Xd)
            cls = sorted(known_dk[LABEL].unique())
            r = recalls(known_dk[LABEL], p, cls)
            rows.append({"direction": "ours->Darknet", "features": fs, "model": m,
                         "mean_recall": np.mean(list(r.values())), **r})
            log(f"\nours->Darknet  {fs:22s} {m:6s} mean recall {np.mean(list(r.values())):.3f}  "
                + " ".join(f"{c}={v:.3f}" for c, v in r.items()))
            for c in cls:
                log(f"     {c:6s} predicted as: {confusion_line(known_dk[LABEL], p, c)}")
            # darknet -> ours (shared classes only)
            shared = [c for c in cls if c in set(ours[LABEL])]
            tr = known_dk[known_dk[LABEL].isin(shared)]
            te = ours[ours[LABEL].isin(shared)]
            model = MODELS[m]().fit(Xd.loc[tr.index], tr[LABEL])
            p = model.predict(Xo.loc[te.index])
            r = recalls(te[LABEL], p, shared)
            rows.append({"direction": "Darknet->ours", "features": fs, "model": m,
                         "mean_recall": np.mean(list(r.values())), **r})
            log(f"Darknet->ours  {fs:22s} {m:6s} mean recall {np.mean(list(r.values())):.3f}  "
                + " ".join(f"{c}={v:.3f}" for c, v in r.items()))
    res = pd.DataFrame(rows)
    res.round(4).to_csv(OUT / "cross_dataset_results.csv", index=False)
    log("\nSummary (mean per-class recall):\n" +
        res.pivot_table(index=["features", "model"], columns="direction", values="mean_recall").round(3).to_string())

    # 3 extraction-tool shift
    doh = load_doh()
    feats6 = list(DOH_MAP.values())
    Xo6 = ours[feats6].replace([np.inf, -np.inf], np.nan).fillna(0)
    rf6 = MODELS["RF"]().fit(Xo6, ours[LABEL])
    acc_ours = recall_score(ours[LABEL], rf6.predict(Xo6), average="macro")
    p = pd.Series(rf6.predict(doh[feats6]))
    log(f"\n3. Extraction-tool shift (6 shared features). Training recall on ours = {acc_ours:.3f}")
    for kind in ["DoH", "NonDoH"]:
        m = (doh["meta_doh"] == kind).values
        log(f"   DoHBrw {kind:6s}: predicted HTTPS {(p[m] == 'HTTPS').mean():.1%}; "
            f"all predictions: {p[m].value_counts(normalize=True).round(3).to_dict()}")

    # 4 open-set: Tor as unknown
    log("\n4. Open-set across datasets: train on ours, Darknet Tor = unknown")
    os_rows = []
    for fs in ["cleaned - init window", "invariant"]:
        Xo, Xd = fs_ours[fs], fs_dk[fs]
        is_unk = (dk[LABEL] == "Tor").values
        rf = MODELS["RF"]().fit(Xo, ours[LABEL])
        s = {"maxprob": 1 - rf.predict_proba(Xd).max(1)}
        iso = IsolationForest(n_estimators=200, random_state=SEED, n_jobs=-1).fit(Xo)
        s["iforest"] = -iso.score_samples(Xd)
        qt = QuantileTransformer(output_distribution="normal", random_state=SEED).fit(Xo)
        ref = ours.sample(30_000, random_state=SEED).index
        nn = NearestNeighbors(n_neighbors=5, n_jobs=-1).fit(qt.transform(Xo.loc[ref]))
        s["knn_dist"] = nn.kneighbors(qt.transform(Xd))[0].mean(1)
        for k, v in s.items():
            os_rows.append({"features": fs, "method": k, "auroc_tor_vs_known": roc_auc_score(is_unk, v)})
    os_df = pd.DataFrame(os_rows)
    os_df.round(4).to_csv(OUT / "openset_tor.csv", index=False)
    log(os_df.round(3).to_string(index=False))
    log.save(OUT / "phase3b_report.txt")


if __name__ == "__main__":
    main()
