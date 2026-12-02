"""Two explanatory diagrams for the thesis report: the flow-classification pipeline
(with the points where shortcuts enter) and the methodology flowchart."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from thesis_style import apply

apply()
from matplotlib.patches import FancyBboxPatch

from common import RESULTS

OUT = RESULTS / "figures"
BLUE, ORANGE, GREY, GREEN = "#000000", "#555555", "#000000", "#000000"


def box(ax, x, y, w, h, text, fc="#E8F1F8", ec=BLUE, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="square,pad=0.02",
                                fc="white", ec="black", lw=1.3))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal", wrap=True)


def arrow(ax, x1, y1, x2, y2, color=GREY, style="-|>", ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=1.4, linestyle=ls))


def pipeline():
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    xs = [1.0, 3.0, 5.0, 7.0, 9.0]
    labels = ["Network traffic\n(packet capture,\n.pcap)", "Flow extractor\n(CICFlowMeter)",
              "Flow records\n(~80 statistical\nfeatures / flow)", "ML classifier\n(RF, GBDT,\nk-NN, MLP)",
              "Predicted class\nDNS / FTP / SSH /\nHTTPS / VPN"]
    for x, t in zip(xs, labels):
        box(ax, x, 2.3, 1.7, 1.1, t)
    for a, b in zip(xs, xs[1:]):
        arrow(ax, a + 0.86, 2.3, b - 0.86, 2.3)
    shortcuts = [(1.0, "capture host,\ncapture window"), (3.0, "extractor version,\ntime units, bugs"),
                 (5.0, "ports, IP addresses,\nTCP initial window")]
    for x, t in shortcuts:
        box(ax, x, 0.55, 1.75, 0.75, t, fc="#FBEEE3", ec=ORANGE, fs=8)
        arrow(ax, x, 0.93, x, 1.74, color=ORANGE, ls="--")
    ax.text(7.0, 0.55, "Shortcut: the model learns\nthese artifacts instead of\nprotocol behaviour",
            ha="center", va="center", fontsize=8.5, color=ORANGE, style="italic")
    fig.tight_layout()
    fig.savefig(OUT / "fig0_pipeline.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def methodology():
    steps = [
        ("Literature review", "flow features, shortcut learning, open-set"),
        ("Dataset collection", "249,792 flows + Darknet2020, DoHBrw-2020"),
        ("Phase 1: Data hygiene", "duplicates, timestamps, time units"),
        ("Phase 2: Shortcut audit (O1)", "single feature, NMI, confounder predictor"),
        ("Phase 3: Honest benchmark (O2)", "random / time / host / day / cross-dataset"),
        ("Phases 5-6: Invariant features + models (O3)", "RF, HistGB, k-NN, MLP + SHAP"),
        ("Phase 7: Unknown-traffic detection (O4)", "max-prob, k-NN distance, Isolation Forest"),
        ("Phase 8: Incremental learning (O5)", "retrain, add-trees, gated, replay-RF"),
        ("Results, robustness and recommendation", "5 seeds, with / without 'other'"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 9.2))
    n = len(steps)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, n * 1.0 + 0.2)
    ax.axis("off")
    for i, (title, sub) in enumerate(steps):
        y = n - i - 0.4
        core = 2 <= i <= 5
        box(ax, 5, y, 7.6, 0.72, "", fc="#E6F4EF" if core else "#E8F1F8", ec=GREEN if core else BLUE)
        ax.text(5, y + 0.13, title, ha="center", va="center", fontsize=13, weight="bold", color="black")
        ax.text(5, y - 0.17, sub, ha="center", va="center", fontsize=11.5, color="black")
        if i < n - 1:
            arrow(ax, 5, y - 0.37, 5, y - 0.62)
    ax.text(9.15, n - 3.9, "Part A", rotation=90, ha="center", va="center", fontsize=9, color=GREEN, weight="bold")
    ax.text(9.15, n - 6.9, "Part B", rotation=90, ha="center", va="center", fontsize=9, color=BLUE, weight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig0_methodology.png", dpi=300, bbox_inches="tight")
    plt.close(fig)




def methodology_v2():
    steps = [
        ("Literature review", "flow features, shortcut learning, dataset audits", "#E8F1F8", BLUE),
        ("Datasets", "5 public encrypted-traffic datasets + own case study", "#E8F1F8", BLUE),
        ("Part A1 · FlowAudit tool", "11 model-independent shortcut checks", "#E6F4EF", GREEN),
        ("Part A2 · Audit of public datasets", "usual vs honest accuracy = inflation", "#E6F4EF", GREEN),
        ("Part A3 · Case study: own dataset", "time units, extractor bug, cross-dataset", "#E6F4EF", GREEN),
        ("Part B · RobustFlow", "clean data + environment weights + service port", "#FCEFD0", "#E69F00"),
        ("Part C1 · Unknown-traffic detection", "Isolation Forest, k-NN distance, max-prob", "#F3E6F0", "#CC79A7"),
        ("Part C2 · Incremental learning", "gated and replay-RF from 10 flows", "#F3E6F0", "#CC79A7"),
        ("Results and recommendations", "5 seeds, ablations, limitations", "#E8F1F8", BLUE),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 9.2))
    n = len(steps)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, n * 1.0 + 0.2)
    ax.axis("off")
    for i, (title, sub, fc, ec) in enumerate(steps):
        y = n - i - 0.4
        box(ax, 5, y, 7.6, 0.72, "", fc=fc, ec=ec)
        ax.text(5, y + 0.13, title, ha="center", va="center", fontsize=13, weight="bold", color="black")
        ax.text(5, y - 0.17, sub, ha="center", va="center", fontsize=11.5, color="black")
        if i < n - 1:
            arrow(ax, 5, y - 0.37, 5, y - 0.62)
    fig.tight_layout()
    fig.savefig(OUT / "fig0_methodology_v2.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("ok v2")


if __name__ == "__main__":
    pipeline()
    methodology()
    methodology_v2()
