# simulation/reward.py
"""
DYNAPRO multi-turn-aware reward (MR).

R*(t|g) = alpha * R_task + beta * (R_info_gap + R_latent_need) - gamma * R_cost
R_cost  = lam * token_amount + llm_cost   (uncapped, as in collabllm; lam 0.2 medium, 1.0 math/code,
          so gamma*lam = collabllm's token weights 0.1 / 0.5)
info_gap and latent_need are added, not max'd: with max, a high info_gap (common under
whole-conversation judging) left almost no credit for surfacing a latent need.

Look-ahead rollouts always run under a fixed, non-proactive baseline
(method="none", no tracker) — matching collabllm's design. This isolates
the value of the candidate turn being scored against a steady, predictable
continuation, rather than confounding it with an assumed future strategy.
"""

from __future__ import annotations

import logging
import statistics as stats
from typing import Any, Dict, List, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

from simulation.metric import SingleTurnOrChatMetric
from simulation.simulate import ChatSessionSimulator
from utils.template import strip_system_prompt
from utils.api_tracking import sum_stats, tag_stats
import simulation.metrics

logger = logging.getLogger(__name__)

# ── Domain routing for R_task ────────────────────────────────────────────────
# Medical intentionally left unmapped for now.
TASK_METRIC_SIGNATURES: Dict[str, str] = {
    "document editing": "document->bleu",
    "math tutoring": "answer->accuracy",
    "code generation": "runnable code->pass_rate",
}


def _score_one_metric(
    signature: str,
    messages: List[Dict[str, str]],
    metric_kwargs: Dict[str, Any],
    prompt: str,
    completion: str,
    metadata: Dict[str, Any] | None,
) -> Tuple[float, dict]:
    metric = SingleTurnOrChatMetric(signature=signature, **metric_kwargs)
    return metric(
        messages=messages,
        single_turn_prompt=prompt,
        single_turn_completion=completion,
        metadata=metadata,
    )


def _get_generation_stats(session) -> dict:
    """Sum a look-ahead rollout's own generation cost (user + assistant calls; no
    tracker since the baseline rollout always runs with use_tracker=False)."""
    if not isinstance(session, dict):
        return {}
    turn_totals = [t.get("total_stats") for t in session.get("turn_stats", []) if t.get("total_stats")]
    return sum_stats(*turn_totals)


def _log_reward_summary(reward_dict: Dict[str, List[float]]) -> None:
    rows = []
    for name, vals in reward_dict.items():
        if name == "api_stats":
            continue
        mu = stats.mean(vals)
        sd = stats.stdev(vals) if len(vals) > 1 else 0.0
        rows.append((name, f"{mu:.3f}", f"{sd:.3f}"))

    header = ("Component", "Mean", "Std")
    try:
        from tabulate import tabulate
        table = "\n" + tabulate(rows, headers=header, tablefmt="github")
    except ImportError:
        colw = [max(len(x) for x in col) for col in zip(*([header] + rows))]
        fmt = "  ".join(f"{{:<{w}}}" for w in colw)
        table = "\n" + fmt.format(*header) + "\n" + "\n".join(fmt.format(*r) for r in rows)

    logger.info("Reward component breakdown:%s", table)


def multiturn_aware_reward(
    *,
    task_desc: str,
    single_turn_prompt: str,
    single_turn_completion: str,
    metadata: Dict[str, Any] | None = None,
    reward_generation_kwargs: Dict[str, Any] | None = None,
    alpha: float = 1.0,
    beta: float = 0.5,
    gamma: float = 0.5,
    lam: float = 0.5,
    max_metric_workers: int = 16,
    return_details: bool = False,
    **chat_simulation_kwargs,
) -> Dict[str, Any]:
    """
    Compute DYNAPRO's trajectory-level reward for `num_samples` look-ahead
    rollouts continuing from `chat_history` (passed via **chat_simulation_kwargs).

    R*(t|g) = alpha * R_task + beta * (R_info_gap + R_latent_need) - gamma * R_cost
    R_cost  = lam * token_amount + llm_cost   (uncapped, as in collabllm; lam 0.2 medium, 1.0 math/code)
    """
    reward_generation_kwargs = reward_generation_kwargs or {}

    if task_desc not in TASK_METRIC_SIGNATURES:
        raise ValueError(
            f"No R_task metric configured for task_desc='{task_desc}'. "
            f"Available: {list(TASK_METRIC_SIGNATURES)} (medical not yet configured)."
        )
    task_signature = TASK_METRIC_SIGNATURES[task_desc]

    # Fixed baseline for the look-ahead rollout, regardless of which candidate is being scored — see module docstring.
    chat_simulation_kwargs["method"] = "none"
    chat_simulation_kwargs["use_tracker"] = False

    # ── 1. Generate look-ahead rollouts ──────────────────────────────────────
    raw_sessions = ChatSessionSimulator().run_chat_simulation(
        task_desc=task_desc,
        single_turn_prompt=single_turn_prompt,
        **chat_simulation_kwargs,
    )

    # session dict format: {"conversation": [...], "intent_states": [...], "turn_stats": [...]}
    sessions: List[List[Dict[str, str]]] = []
    generation_stats: List[dict] = []
    for s in raw_sessions:
        conv = s["conversation"] if isinstance(s, dict) else s
        sessions.append(strip_system_prompt(conv))
        generation_stats.append(_get_generation_stats(s))

    n_conv = len(sessions)

    # ── 2. Score every atomic metric, per rollout, in parallel ────────────────
    atomic_metrics = ["info_gap", "latent_need", "token_amount", "llm_cost"]
    raw: Dict[str, List[float]] = {m: [0.0] * n_conv for m in (atomic_metrics + ["task"])}
    metric_stats: List[List[dict]] = [[] for _ in range(n_conv)]

    with ThreadPoolExecutor(max_workers=max_metric_workers) as pool:
        fut_to_ctx = {}
        for conv_idx, messages in enumerate(sessions):
            fut_to_ctx[pool.submit(
                _score_one_metric, task_signature, messages, reward_generation_kwargs,
                single_turn_prompt, single_turn_completion, metadata,
            )] = (conv_idx, "task")
            for m in atomic_metrics:
                fut_to_ctx[pool.submit(
                    _score_one_metric, m, messages, reward_generation_kwargs,
                    single_turn_prompt, single_turn_completion, metadata,
                )] = (conv_idx, m)

        for fut in as_completed(fut_to_ctx):
            conv_idx, name = fut_to_ctx[fut]
            # A failed extraction or judge call raises here; build_dataset drops the whole
            # conversation (same as collabllm) so no fallback score enters the data.
            score, metric_stats_i = fut.result()
            raw[name][conv_idx] = score
            metric_stats[conv_idx].append(tag_stats(metric_stats_i, "judge"))

    print("RAW METRIC SCORES:", raw)  # ← temporary debug line

    # ── 3. Combine into DYNAPRO's formula, per rollout ─────────────────────────
    reward_dict: Dict[str, List[float]] = {
        "task": raw["task"],
        "info_gap": raw["info_gap"],
        "latent_need": raw["latent_need"],
        "proactivity": [0.0] * n_conv,
        "token_amount": raw["token_amount"],
        "llm_cost": raw["llm_cost"],
        "cost": [0.0] * n_conv,
        "MR": [0.0] * n_conv,
        "api_stats": [{} for _ in range(n_conv)],
    }

    for i in range(n_conv):
        proactivity = raw["info_gap"][i] + raw["latent_need"][i]
        cost = lam * raw["token_amount"][i] + raw["llm_cost"][i]
        mr = alpha * raw["task"][i] + beta * proactivity - gamma * cost

        reward_dict["proactivity"][i] = proactivity
        reward_dict["cost"][i] = cost
        reward_dict["MR"][i] = mr
        reward_dict["api_stats"][i] = sum_stats(generation_stats[i], *metric_stats[i])

    _log_reward_summary(reward_dict)

    if return_details:
        return reward_dict, sessions
    return reward_dict