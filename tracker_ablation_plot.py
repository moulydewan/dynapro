"""Recreate the three-panel tracker-ablation figure.
Run: python tracker_ablation_exact.py
Outputs: tracker_ablation_exact.png and tracker_ablation_exact.pdf
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

DOMAINS = ["Medium", "MATH-Hard", "BigCodeBench"]
CONFIGS = [
    ("DynaPro (Prompt)", "#79ADF0"),
    ("DynaPro (Prompt+Tracker)", "#1765D1"),
    ("DynaPro (DPO)", "#F4AA36"),
    ("DynaPro (DPO+Tracker)", "#C75D39"),
]
DATA = {
    "Task Performance ↑": np.array([
        [.44, .52, .46, .51],
        [.49, .48, .60, .54],
        [.30, .30, .30, .38],
    ]),
    "Information-Gap Resolution ↑": np.array([
        [.43, .57, .41, .53],
        [.21, .13, .11, .21],
        [.07, .62, .03, .59],
    ]),
    "Latent-need Discovery ↑": np.array([
        [.04, .13, .01, .15],
        [.10, .16, .09, .14],
        [.04, .09, .02, .16],
    ]),
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), dpi=180)
x = np.arange(3)
w = 0.19
for ax, (metric, values) in zip(axes, DATA.items()):
    for j, (_, color) in enumerate(CONFIGS):
        bars = ax.bar(
            x + (j - 1.5) * w, values[:, j],
            width=w * .94, color=color, edgecolor="#555555", linewidth=.45,
        )
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width()/2,
                bar.get_height() + .014,
                f"{bar.get_height():.2f}",
                ha="center", va="bottom", fontsize=7.5,
            )
    ax.set_xticks(x, DOMAINS, fontsize=9)
    ax.set_title(metric, fontsize=12.5, fontweight="bold", pad=17)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.17, linestyle="--")
    ax.set_axisbelow(True)
    ax.set_ylim(0, .76 if "task" in metric.lower() else (.75 if "gap" in metric.lower() else .24))

fig.legend(
    handles=[Patch(facecolor=c, edgecolor="#555555", linewidth=.5, label=label)
             for label, c in CONFIGS],
    ncol=4, loc="lower center", bbox_to_anchor=(.5, -.015),
    frameon=False, fontsize=10,
)
# fig.suptitle("Effect of Dynamic Intent Tracking", fontsize=16, fontweight="bold", y=1.04)
fig.tight_layout(rect=[0, .09, 1, 1])
output_dir = Path(__file__).resolve().parent / "figures"
output_dir.mkdir(exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(output_dir / f"tracker_ablation_exact.{ext}", dpi=240,
                bbox_inches="tight", facecolor="white")
plt.show()
