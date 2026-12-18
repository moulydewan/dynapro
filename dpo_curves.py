# dpo_curves.py — DPO training curves per domain: loss, preference accuracy (train vs held-out), reward margin.
# Reads output/dpo_logs/<domain>_trainer_state.json (copied from erebor checkpoints).
#   python dpo_curves.py  -> figures/dpo_curves.pdf + .png
import json
import os

import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12})
DOMAINS = [("medium", "Medium", "#2a78d6"), ("math_hard", "MATH-Hard", "#eb6834"),
           ("bigcodebench", "BigCodeBench", "#1baf7a")]
PANELS = [("loss", "eval_loss", "DPO loss ↓"),
          ("rewards/accuracies", "eval_rewards/accuracies", "Preference accuracy ↑"),
          ("rewards/margins", "eval_rewards/margins", "Reward margin ↑")]


def smooth(vals, a=0.8):  # exponential moving average, like W&B smoothing
    out, s = [], vals[0]
    for v in vals:
        s = a * s + (1 - a) * v
        out.append(s)
    return out


fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for d, name, color in DOMAINS:
    hist = json.load(open(f"output/dpo_logs/{d}_trainer_state.json"))["log_history"]
    for ax, (tkey, ekey, title) in zip(axes, PANELS):
        tr = [(h["epoch"], h[tkey]) for h in hist if tkey in h]
        ev = [(h["epoch"], h[ekey]) for h in hist if ekey in h]
        if tr:  # training: smoothed solid line
            ep, v = zip(*tr)
            ax.plot(ep, smooth(list(v)), color=color, lw=2.2, label=f"{name} (train)")
        if ev:  # held-out: dashed with markers
            ep, v = zip(*ev)
            ax.plot(ep, v, color=color, lw=1.6, ls="--", marker="o", ms=3.5, label=f"{name} (held-out)")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Epoch")
for ax in axes:
    ax.grid(color="#efeeea", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
handles, labels = axes[1].get_legend_handles_labels()
fig.legend(handles, labels, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.08), frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1))
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/dpo_curves.pdf", bbox_inches="tight")
fig.savefig("figures/dpo_curves.png", dpi=200, bbox_inches="tight")
print("saved figures/dpo_curves.pdf and figures/dpo_curves.png")