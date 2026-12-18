# bootstrap_ci.py — paired bootstrap 95% CIs: DynaPro (DPO+Tracker) vs Base and vs CollabLLM.
#   python bootstrap_ci.py
import json

import numpy as np

TASK = {"medium": "bleu", "math_hard": "accuracy", "bigcodebench": "pass_rate"}
FOLDERS = {  # which eval folder backs each row
    "medium": {"base": "none", "collab": "proact", "dynapro": "dpo_tracker"},
    "math_hard": {"base": "none", "collab": "proact", "dynapro": "dpo_tracker"},
    "bigcodebench": {"base": "none_v1", "collab": "proact", "dynapro": "dpo_tracker"},
}
B, rng = 10_000, np.random.default_rng(0)


def scores(domain, folder, metric):
    rows = json.load(open(f"output/eval/{domain}/{folder}/eval_details.json"))
    return {r["single_turn_prompt"]: r["scores"][metric] for r in rows if metric in r["scores"]}


for d, f in FOLDERS.items():
    print(f"\n== {d}")
    for metric in [TASK[d], "info_gap", "latent_need"]:
        dyn = scores(d, f["dynapro"], metric)
        for name in ["base", "collab"]:
            other = scores(d, f[name], metric)
            keys = sorted(set(dyn) & set(other))  # paired: same test tasks only
            diff = np.array([dyn[k] - other[k] for k in keys])
            boot = rng.choice(diff, (B, len(diff)), replace=True).mean(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            sig = "*" if lo > 0 or hi < 0 else " "
            print(f"  {metric:12} DynaPro − {name:6}  Δ={diff.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}] {sig}  (n={len(keys)})")