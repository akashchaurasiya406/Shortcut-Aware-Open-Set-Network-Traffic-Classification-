"""Figure: reported vs rebuilt (paper protocol) vs honest, for the two reproduced papers."""
import matplotlib.pyplot as plt
from src.thesis_style import apply

apply()
import numpy as np
from src.flowaudit.datasets import ROOT

rows = [("Talabani 2025\nbenign vs malicious DoH\nXGBoost", 0.999, 1.000, 0.676),
        ("Talabani 2025\n3-class DoH\nXGBoost", 0.995, 0.989, 0.803),
        ("Lashkari 2017\nTor vs non-Tor\nC4.5", 0.992, 0.980, 0.943),
        ("Lashkari 2017\n8 Tor applications\nRandom Forest", 0.838, 0.856, 0.250)]
x = np.arange(len(rows)); w = 0.26
fig, ax = plt.subplots(figsize=(9, 4.2))
for i, (lab, c) in enumerate([("Reported in paper", "#ffffff"), ("Rebuilt, paper's protocol", "#7f7f7f"), ("Rebuilt, unseen hosts/servers", "#3a3a3a")]):
    v = [r[i + 1] for r in rows]
    b = ax.bar(x + (i - 1) * w, v, w, label=lab, color=c)
    ax.bar_label(b, fmt="%.2f", fontsize=8, padding=2)
ax.set_xticks(x, [r[0] for r in rows], fontsize=8.5)
ax.set_ylim(0, 1.12); ax.set_ylabel("Score")
ax.legend(fontsize=8.5, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.13))
fig.tight_layout()
out = ROOT / "results" / "figures" / "flowaudit" / "fa5_reproduce.png"
fig.savefig(out, dpi=200); print(out)
