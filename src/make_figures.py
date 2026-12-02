"""Task B - thesis figures from the saved result CSVs (no model training here).

Output: results/figures/*.png (300 dpi)
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from thesis_style import apply

import numpy as np
import pandas as pd

from common import LABEL, RAW, RESULTS

OUT = RESULTS / "figures"
OUT.mkdir(exist_ok=True)
# Okabe-Ito colour-blind-safe palette
C = ["#3a3a3a", "#b5b5b5", "#9b1c1c", "#7f7f7f", "#e3e3e3", "#5b5b5b", "#d0d0d0", "#000000"]
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True})
apply()


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def bars(ax, table, colors=C, width=0.8):
    n = table.shape[1]
    x = np.arange(len(table))
    for i, col in enumerate(table.columns):
        ax.bar(x + (i - (n - 1) / 2) * width / n, table[col].values, width / n, label=str(col), color=colors[i % len(colors)])
    ax.set_xticks(x, table.index, rotation=0)


def fig_units():
    raw = pd.read_csv(RAW, usecols=[LABEL, "Flow Duration"])
    clean = pd.read_pickle(RESULTS.parent / "data" / "processed" / "clean.pkl")[[LABEL, "Flow Duration"]]
    order = ["DNS", "FTP", "HTTPS", "SSH", "VPN", "other"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
    for ax, df, title in [(axes[0], raw, "Raw (mixed units)"), (axes[1], clean, "After Phase 1 (seconds)")]:
        data = [np.log10(df.loc[df[LABEL] == c, "Flow Duration"].clip(lower=1e-7)) for c in order]
        ax.boxplot(data, tick_labels=order, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor=C[5], alpha=0.6), medianprops=dict(color="black"))
        ax.set_title(title)
        ax.set_ylabel("log10(Flow Duration)")
    save(fig, "fig1_flow_duration_units.png")


def fig_single_feature():
    sf = pd.read_csv(RESULTS / "phase2" / "single_feature_f1.csv").head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.barh(sf.feature, sf.macro_f1, color=[C[3] if f in ("Dst Port", "Src Port") else C[0] for f in sf.feature])
    ax.axvline(1 / 6, ls="--", color="grey")
    ax.text(1 / 6 + 0.01, 0.2, "chance (6 classes)", color="grey", fontsize=8)
    ax.set_xlabel("Macro-F1 of a depth-4 tree on ONE feature")
    ax.set_xlim(0, 1)
    ax.set_title("A single feature almost identifies the class")
    save(fig, "fig2_single_feature_f1.png")


def fig_confounder():
    cp = pd.read_csv(RESULTS / "phase2" / "confounder_predictor.csv")
    lab = cp["class"] + " / " + cp.confounder.str.replace("meta_", "")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(cp))
    ax.bar(x - 0.2, cp.chance_f1, 0.4, label="chance", color="lightgrey")
    ax.bar(x + 0.2, cp.macro_f1, 0.4, label="features predict environment", color=C[3])
    ax.set_xticks(x, lab, rotation=35, ha="right")
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0, 1.05)
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_title("Inside one class, features reveal the capture host / day / unit", pad=30)
    save(fig, "fig3_confounder_predictor.png")


def fig_splits():
    t = pd.read_csv(RESULTS / "phase3_no_other" / "recall_by_split.csv", index_col=0)
    t.columns = ["random", "time-forward", "unseen host", "unseen day"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bars(ax, t.fillna(0))
    for i, (cls, row) in enumerate(t.iterrows()):
        for j, v in enumerate(row):
            if np.isnan(v):
                ax.text(i + (j - 1.5) * 0.2, 0.02, "n/a", ha="center", fontsize=6, rotation=90, color="grey")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Recall")
    ax.legend(ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_title("Random Forest, without 'other': only a new HOST hurts", pad=28)
    save(fig, "fig4_recall_by_split.png")


def fig_cross_dataset():
    rows = []
    for name, suf in [("with 'other'", ""), ("without 'other'", "_no_other")]:
        d = pd.read_csv(RESULTS / f"phase3b{suf}" / "cross_dataset_results.csv")
        d = d[(d.direction == "ours->Darknet") & (d.model == "RF") & (d.features == "invariant")]
        rows.append(d[["DNS", "FTP", "HTTPS", "SSH", "VPN"]].iloc[0].rename(name))
    t = pd.DataFrame(rows).T
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bars(ax, t, colors=[C[3], C[2]])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Recall on Darknet2020")
    ax.legend(frameon=False)
    ax.set_title("Train on our data, test on Darknet2020 (RF, invariant features)")
    save(fig, "fig5_cross_dataset.png")


def fig_models():
    s = pd.read_csv(RESULTS / "phase6_no_other" / "summary.csv")
    t = s.pivot(index="model", columns="features", values="unseen_host").loc[["RF", "HistGB", "MLP", "kNN"]]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bars(ax, t)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Mean recall, unseen host")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_title("Models x feature sets on unseen hosts (without 'other')", pad=30)
    save(fig, "fig6_models_unseen_host.png")


def fig_openset():
    w = pd.read_csv(RESULTS / "phase7_8_no_other" / "openset_results.csv")
    w = w[w.features == "invariant"].groupby("method").auroc.mean().rename("within our data (leave-one-class-out)")
    t = pd.read_csv(RESULTS / "phase3b_no_other" / "openset_tor.csv")
    t = t[t.features == "invariant"].set_index("method").auroc_tor_vs_known.rename("Darknet, Tor = unknown")
    tab = pd.concat([w, t], axis=1).loc[["maxprob", "knn_dist", "iforest"]]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bars(ax, tab, colors=[C[0], C[1]])
    ax.axhline(0.5, ls="--", color="grey")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("AUROC unknown vs known")
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_title("Detecting never-seen traffic (invariant features)", pad=30)
    save(fig, "fig7_openset.png")


def fig_incremental():
    d = pd.read_csv(RESULTS / "phase7_8_no_other" / "incremental_results.csv")
    extra = RESULTS / "taskE" / "incremental_improved.csv"
    if extra.exists():
        d = pd.concat([d, pd.read_csv(extra)], ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, fs in zip(axes, ["cleaned (all 75)", "invariant"]):
        g = d[d.features == fs].groupby(["method", "k"]).new_recall.mean().unstack(0)
        for i, m in enumerate(g.columns):
            ax.plot(g.index, g[m], marker="osD^v"[i % 5], label=m, color=["#000000", "#9b1c1c", "#555555", "#1f3a68", "#8c8c8c"][i % 5], lw=1.6, ms=6)
        ax.set_xscale("log")
        ax.set_xticks([10, 50, 100], ["10", "50", "100"])
        ax.set_xlabel("labelled flows of the new class (k)")
        ax.set_title(fs)
    axes[0].set_ylabel("Recall on the new class")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.suptitle("Adding a new class from a few flows (without 'other')")
    save(fig, "fig8_incremental.png")


if __name__ == "__main__":
    for f in [fig_units, fig_single_feature, fig_confounder, fig_splits, fig_cross_dataset,
              fig_models, fig_openset, fig_incremental]:
        f()
