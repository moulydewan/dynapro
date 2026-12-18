# ablation.py — DynaPro ablations that need no generation or training.
#
# offline_reward_ablation: re-score the stored candidates in output/multiturn/<domain>_multiturn_v2.json
# under reward variants (components removed) and measure how the DPO preference data changes.
#   python ablation.py                      # all three domains
#   python ablation.py medium math_hard     # selected domains
import json
import sys
from typing import Dict, List, Optional, Tuple

# R = alpha*task + beta*(info_gap + latent_need) - gamma*(lam*token_amount + llm_cost)  (simulation/reward.py)
LAM = {"medium": 0.2, "math_hard": 1.0, "bigcodebench": 1.0}
VARIANTS = {  # (alpha, beta_gap, beta_latent, gamma)
    "Full DynaPro":         (1.0, 0.5, 0.5, 0.5),
    "No information-gap":   (1.0, 0.0, 0.5, 0.5),
    "No latent-need":       (1.0, 0.5, 0.0, 0.5),
    "No proactive rewards": (1.0, 0.0, 0.0, 0.5),
    "No interaction cost":  (1.0, 0.5, 0.5, 0.0),
}


def _score(rewards: dict, weights: Tuple[float, ...], lam: float) -> float:
    """Mean multiturn-aware reward over a candidate's rollouts."""
    a, bg, bl, g = weights
    n = len(rewards["task"])
    return sum(
        a * rewards["task"][i] + bg * rewards["info_gap"][i] + bl * rewards["latent_need"][i]
        - g * (lam * rewards["token_amount"][i] + rewards["llm_cost"][i])
        for i in range(n)
    ) / n


def _pair(scores: List[float], minimum_gap: float) -> Optional[Tuple[int, int]]:
    """(chosen, rejected) exactly as MultiturnDataset.to_dpo_dataset: stable sort, best vs worst, margin filter."""
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return (order[0], order[-1]) if scores[order[0]] - scores[order[-1]] >= minimum_gap else None


def offline_reward_ablation(
    domains: List[str] = ("medium", "math_hard", "bigcodebench"),
    data_dir: str = "output/multiturn",
    suffix: str = "_v2",
    minimum_gap: float = 0.02,
) -> Dict[str, Dict[str, dict]]:
    """Per domain and reward variant: Top-1 changed %, Pair changed %, DynaPro-chosen %, tied %, and the
    mean task / info_gap / latent_need / token_amount of the chosen responses.

    A turn counts as Top-1 changed only if Full DynaPro's best candidate is not among the ablated
    reward's (possibly tied) best candidates, so ties are not counted as changes.
    """
    results = {}
    for dom in domains:
        data = json.load(open(f"{data_dir}/{dom}_multiturn{suffix}.json"))
        lam = LAM[dom]
        turns = [t["responses"] for c in data for t in c["turns"] if len(t["responses"]) >= 2]

        full_w = VARIANTS["Full DynaPro"]
        full_scores = [[_score(r["rewards"], full_w, lam) for r in rs] for rs in turns]
        err = max(abs(s - r["score"]) for rs, ss in zip(turns, full_scores) for r, s in zip(rs, ss))
        assert err < 1e-6, f"{dom}: recomputed reward differs from stored score by {err}"
        full_top = [max(range(len(s)), key=lambda i: (s[i], -i)) for s in full_scores]
        full_pairs = [_pair(s, minimum_gap) for s in full_scores]

        results[dom] = {}
        for name, w in VARIANTS.items():
            top_changed = tied = pair_changed = kept = dynapro = 0
            profile = {"task": 0.0, "info_gap": 0.0, "latent_need": 0.0, "token_amount": 0.0}
            for k, rs in enumerate(turns):
                s = [_score(r["rewards"], w, lam) for r in rs]
                best = [i for i in range(len(s)) if abs(s[i] - max(s)) < 1e-9]
                tied += len(best) > 1
                top_changed += full_top[k] not in best
                p = _pair(s, minimum_gap)
                pair_changed += p != full_pairs[k]
                if p:
                    kept += 1
                    chosen = rs[p[0]]
                    dynapro += chosen.get("method") == "dynapro"
                    for key in profile:
                        profile[key] += sum(chosen["rewards"][key]) / len(chosen["rewards"][key])
            n = len(turns)
            results[dom][name] = {
                "turns": n,
                "pairs": kept,
                "top1_changed_pct": 100 * top_changed / n,
                "pair_changed_pct": 100 * pair_changed / n,
                "tied_pct": 100 * tied / n,
                "dynapro_chosen_pct": 100 * dynapro / max(kept, 1),
                **{f"chosen_{key}": v / max(kept, 1) for key, v in profile.items()},
            }
    return results


if __name__ == "__main__":
    domains = sys.argv[1:] or ["medium", "math_hard", "bigcodebench"]
    for dom, rows in offline_reward_ablation(domains).items():
        print(f"\n== {dom} (turns={rows['Full DynaPro']['turns']})")
        print(f"{'variant':22} {'top1 Δ%':>8} {'pair Δ%':>8} {'tied%':>6} {'pairs':>6} {'DynaPro%':>9} "
              f"{'task':>5} {'gap':>5} {'latent':>6} {'tokens':>6}")
        for name, r in rows.items():
            print(f"{name:22} {r['top1_changed_pct']:8.1f} {r['pair_changed_pct']:8.1f} {r['tied_pct']:6.1f} "
                  f"{r['pairs']:6d} {r['dynapro_chosen_pct']:9.1f} {r['chosen_task']:5.2f} {r['chosen_info_gap']:5.2f} "
                  f"{r['chosen_latent_need']:6.2f} {r['chosen_token_amount']:6.2f}")