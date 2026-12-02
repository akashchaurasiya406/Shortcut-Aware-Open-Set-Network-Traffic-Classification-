"""Figures for Part A (audit of public datasets) and Part B (RobustFlow).
Output: results/figures/flowaudit/*.png"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ..thesis_style import apply

import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

from .datasets import ROOT

R = ROOT / "results"
OUT = R / "figures" / "flowaudit"
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GREEN, RED, GREY = "#3a3a3a", "#7f7f7f", "#3a3a3a", "#9b1c1c", "#b5b5b5"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True})
apply()

SHORT = {"own": "Own dataset\n(case study)", "darknet_cat": "Darknet2020\nTor/VPN category", "darknet_app": "Darknet2020\napplications",
         "doh_l1": "DoHBrw-2020\nDoH vs non-DoH", "doh_l2": "DoHBrw-2020\nbenign vs malicious", "tor_a": "ISCX-Tor2016\nTor vs non-Tor",
         "tor_b": "ISCX-Tor2016\nTor applications", "iscx_vpn": "ISCX-VPN2016\napplications", "vnat": "VNAT\napplications"}
ORDER = ["darknet_cat", "darknet_app", "doh_l1", "doh_l2", "tor_a", "tor_b", "iscx_vpn", "vnat", "own"]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def report_card():
    checks = [("D1", "Duplicates"), ("D2", "Conflicting\nduplicates"), ("E1", "Extractor\ntimestamp bug"), ("E2", "Mixed\ntime units"),
              ("S1", "Single-feature\nshortcut"), ("S2", "Port\nshortcut"), ("C1", "Label vs\nhost"), ("C2", "Label vs\nday"),
              ("C3", "Host inside\nclass")]
    val = {"OK": 0, "WARN": 1, "FAIL": 2, "N/A": -1}
    M, ann = [], []
    for d in ORDER:
        r = json.load(open(R / "flowaudit" / f"{d}.json"))
        f = {x["code"]: x for x in r["findings"]}
        M.append([val.get(f.get(c, {}).get("severity", "N/A"), -1) for c, _ in checks])
        ann.append([("" if f.get(c, {}).get("value") is None else
                     f"{f[c]['value']:.0f}%" if c in ("D1", "E1") else f"{f[c]['value']:.2f}") for c, _ in checks])
    M = np.array(M)
    cmap = ListedColormap(["#FFFFFF", "#F2F2F2", "#D9D9D9", "#A6A6A6"])
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.imshow(M + 1, cmap=cmap, vmin=0, vmax=3, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            t = {-1: "n/a", 0: "OK", 1: "warn", 2: "FAIL"}[M[i, j]]
            ax.text(j, i - 0.13, t, ha="center", va="center", fontsize=8.5, weight="bold",
                    color={-1: "#7f7f7f", 0: "#000000", 1: "#000000", 2: "#000000"}[M[i, j]])
            ax.text(j, i + 0.22, ann[i][j], ha="center", va="center", fontsize=7, color="#333333")
    ax.set_xticks(range(len(checks)), [c[1] for c in checks], fontsize=8)
    ax.set_yticks(range(len(ORDER)), [SHORT[d].replace("\n", " · ") for d in ORDER], fontsize=8.5)
    ax.xaxis.tick_top()
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.axhline(len(ORDER) - 1.5, color="black", lw=1.5)
    ax.set_xticks(np.arange(-0.5, len(checks)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(ORDER)), minor=True)
    ax.grid(which="minor", color="black", lw=0.5)
    ax.tick_params(which="minor", length=0)
    save(fig, "fa1_report_card.png")


def inflation():
    rc = pd.read_csv(R / "flowaudit" / "report_card.csv").set_index("id").loc[ORDER]
    x = np.arange(len(rc))
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.bar(x - 0.2, rc["as_published"], 0.4, color=GREY, label="usual random split (as papers report)")
    untestable = rc["host_disjoint"].isna() & rc["time_forward"].isna()   # only a random split exists (ISCX-VPN)
    rc.loc[untestable, "worst_honest"] = np.nan
    ax.bar(x + 0.2, rc["worst_honest"].fillna(0), 0.4, color=RED, label="honest test (unseen host/session or later traffic)")
    for i in np.where(untestable)[0]:
        ax.text(i + 0.2, 0.03, "not\ntestable", ha="center", va="bottom", fontsize=8, style="italic")
    for i, (a, b) in enumerate(zip(rc["as_published"], rc["worst_honest"])):
        if a - b > 0.02:
            ax.text(i, max(a, b) + 0.03, f"−{a - b:.2f}", ha="center", fontsize=9, color="black")
    ax.set_xticks(x, [SHORT[d] for d in ORDER], fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("macro-F1 (Random Forest)")
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_title("Accuracy inflation in public encrypted-traffic datasets", pad=28)
    save(fig, "fa2_inflation.png")


def robust_bars():
    s = pd.read_csv(R / "robustflow" / "summary.csv")
    s = s[(s.split == "host_disjoint") & (~s.task.str.contains("no first"))]
    tid = {"8 application categories": "darknet_app", "Tor / Non-Tor / VPN / NonVPN": "darknet_cat", "DoH vs non-DoH": "doh_l1",
           "benign vs malicious DoH": "doh_l2", "8 Tor application categories (scenario B)": "tor_b",
           "Tor vs non-Tor (scenario A)": "tor_a", "6 protocol classes": "own", "5 application categories": "vnat"}
    s = s.assign(id=[tid[str(t)] for t in s["task"]]).set_index("id")
    s = s.loc[[d for d in ORDER if d in set(s.index)]]
    x = np.arange(len(s))
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.bar(x - 0.2, s["standard"], 0.4, color=GREY, label="standard classifier")
    ax.bar(x + 0.2, s["R1+W+P"], 0.4, color=GREEN, label="RobustFlow (clean + weights + service port)")
    for i, (a, b) in enumerate(zip(s["standard"], s["R1+W+P"])):
        ax.text(i, max(a, b) + 0.03, f"{b - a:+.2f}", ha="center", fontsize=9, color="black")
    ax.set_xticks(x, [SHORT[d] for d in s.index], fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("macro-F1 on unseen hosts / sessions")
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_title("Honest test: standard classifier vs RobustFlow", pad=28)
    save(fig, "fa3_robustflow.png")


def ablation():
    s = pd.read_csv(R / "robustflow" / "summary.csv")
    s = s[~s.task.str.contains("no first")]
    comps = ["R1", "R1+W", "R1+P", "R1+W+P"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, split, t in zip(axes, ["host_disjoint", "random_clean"], ["Unseen hosts / sessions", "Random split"]):
        d = s[s.split == split]
        g = [(d[c] - d["standard"]).mean() for c in comps]
        ax.bar(comps, g, color=[GREEN if v > 0 else RED for v in g])
        for i, v in enumerate(g):
            ax.text(i, v + 0.006 if v >= 0 else v / 2, f"{v:+.3f}", ha="center", va="bottom" if v >= 0 else "center",
                    fontsize=9, color="black" if v >= 0 else "white", weight="bold")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(t, fontsize=10)
    axes[0].set_ylabel("mean change vs standard (macro-F1)")
    fig.suptitle("What each RobustFlow component adds (mean over all tasks)", fontsize=10.5)
    save(fig, "fa4_ablation.png")


if __name__ == "__main__":
    report_card()
    inflation()
    robust_bars()
    ablation()
