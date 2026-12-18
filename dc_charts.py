import matplotlib.pyplot as plt
import numpy as np

# ---- Data ----
methods = ["Baseline", "Generic Proactivity", "DynaPro"]
colors = ["#1A9988", "#EB5600", "#6AA4C8"]

bertscore_f1 = [0.823, 0.834, 0.839]
bertscore_std = [0.022, 0.039, 0.019]
corpus_bleu = [0.047, 0.109, 0.102]
clarify_rate = [0.2, 0.3, 0.4]

data = [
    ("BERTScore F1", bertscore_f1),
    ("BERTScore Std", bertscore_std),
    ("Corpus BLEU", corpus_bleu),
    ("Clarify Rate", clarify_rate),
]

# ---- Plot ----
fig, axes = plt.subplots(2, 2, figsize=(10, 10))

for ax, (title, values) in zip(axes.flat, data):
    bars = ax.bar(methods, values, color=colors, width=0.6)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, max(values) * 1.25)
    ax.tick_params(axis="x", rotation=15, labelsize=9)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(values) * 0.02,
            f"{val:.3f}" if val < 1 else f"{val:.2f}",
            ha="center", va="bottom", fontsize=9
        )

fig.suptitle("DynaPro Evaluation Metrics", fontsize=16, fontweight="bold", y=0.98)
fig.tight_layout(rect=[0, 0, 1, 0.96])

fig.savefig("medium_dynapro.png", dpi=300, bbox_inches="tight")
print("Saved metrics_grid.png")