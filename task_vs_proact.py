# task_vs_proact.py — task completion vs proactivity, one scatter panel per domain.
# Values are the exact numbers reported in Table 1 (50 test tasks, Llama-3.1-8B), not read from
# output/eval, because some folders were rerun (medium/math none+proact) and code Base uses none_v1.
#   python task_vs_proact.py         -> figures/task_vs_proact.pdf + figures/task_vs_proact.png
import os

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

plt.rcParams.update({"font.size": 13, "axes.titlesize": 16, "axes.labelsize": 14,
                     "xtick.labelsize": 12, "ytick.labelsize": 12})

DOMAINS = [  # (key, panel title, x label)
    ("medium", "Medium", "Task completion (BLEU)"),
    ("math_hard", "MATH-Hard", "Task completion (accuracy)"),
    ("bigcodebench", "BigCodeBench", "Task completion (pass rate)"),
]
METHODS = [  # (key, label, color, marker, size) — baselines: two pink shades; DynaPro variants: distinct hues
    ("none", "Base", "#f2a7c6", "o", 220),
    ("proact", "Proactive Base", "#b02a66", "o", 220),
    ("sft", "DynaPro (SFT)", "#eb6834", "D", 240),
    ("dpo", "DynaPro (DPO)", "#1baf7a", "s", 260),
    ("dpo_tracker", "DynaPro (DPO+Tracker)", "#2a78d6", "*", 900),
]
# (task, info_gap, latent_need) per domain and method — same runs as Table 1
VALUES = {
    "medium": {
        "none": (0.426, 0.095, 0.032), "proact": (0.496, 0.352, 0.004),
        "sft": (0.476, 0.381, 0.034), "dpo": (0.459, 0.410, 0.014),
        "dpo_tracker": (0.508, 0.534, 0.153),
    },
    "math_hard": {
        "none": (0.680, 0.072, 0.105), "proact": (0.360, 0.065, 0.116),
        "sft": (0.640, 0.190, 0.120), "dpo": (0.600, 0.110, 0.090),
        "dpo_tracker": (0.540, 0.211, 0.142),
    },
    "bigcodebench": {
        "none": (0.320, 0.002, 0.042), "proact": (0.260, 0.448, 0.017),
        "sft": (0.380, 0.062, 0.042), "dpo": (0.300, 0.032, 0.024),
        "dpo_tracker": (0.380, 0.591, 0.157),
    },
}

# label placement: (dx, dy) in points, horizontal and vertical alignment; default is centered above the marker.
DEFAULT_OFFSET = (0, 12, "center", "bottom")
LABEL_OFFSETS = {
    # Medium: DPO and SFT nearly overlap -> DPO label left, SFT label above; Proactive Base label below
    ("medium", "dpo"): (-14, 0, "right", "center"),
    ("medium", "sft"): (0, 12, "center", "bottom"),
    ("medium", "proact"): (0, -14, "center", "top"),
    ("medium", "dpo_tracker"): (0, 16, "center", "bottom"),
    # MATH-Hard: DPO label above its square, Base label below its dot, SFT label to the right
    ("math_hard", "dpo"): (0, 14, "center", "bottom"),
    ("math_hard", "none"): (0, -14, "center", "top"),
    ("math_hard", "sft"): (14, 0, "left", "center"),
    ("math_hard", "dpo_tracker"): (0, 16, "center", "bottom"),
    # BigCodeBench: DPO and Base are close -> DPO label left, Base label right; SFT label to the right
    ("bigcodebench", "dpo"): (-14, 0, "right", "center"),
    ("bigcodebench", "none"): (14, 0, "left", "center"),
    ("bigcodebench", "sft"): (14, 0, "left", "center"),
    ("bigcodebench", "dpo_tracker"): (0, 16, "center", "bottom"),
}

fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
for ax, (domain, title, xlabel) in zip(axes, DOMAINS):
    for m, label, color, marker, size in METHODS:
        task, gap, latent = VALUES[domain][m]
        x, y = task, (gap + latent) / 2
        ax.scatter(x, y, s=size, c=color, marker=marker, edgecolors="white", linewidths=1.6, zorder=3)
        dx, dy, ha, va = LABEL_OFFSETS.get((domain, m), DEFAULT_OFFSET)
        ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                    fontsize=12, color="#0b0b0b", zorder=4,
                    fontweight="bold" if m == "dpo_tracker" else "normal")

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.grid(color="#efeeea", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b5b4ae")
    ax.margins(x=0.22, y=0.25)
axes[0].set_ylabel("Proactivity  (Gap + Latent) / 2")

fig.tight_layout(w_pad=1.5)
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/task_vs_proact.pdf", bbox_inches="tight")
fig.savefig("figures/task_vs_proact.png", dpi=200, bbox_inches="tight")
print("saved figures/task_vs_proact.pdf and figures/task_vs_proact.png")