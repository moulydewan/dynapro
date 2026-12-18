# simulation/synthetic.py
"""
DYNAPRO synthetic multi-turn data generation.

At every assistant (decision) turn: the tracker runs once on the committed history
plus the previous intent state, giving a shared pre-response I_t. Sample
`num_candidate_responses` candidates — a mix of `method` (dynapro), which all receive
this same I_t, and `none` (plain baseline, never receives I_t), per
`dynapro_prompt_ratio`. Score each candidate by running `multiturn_aware_reward`'s
look-ahead rollout — a fixed, non-proactive baseline continuation regardless
of which candidate is being scored, matching collabllm's design (see
simulation/reward.py). Pick the best-scoring candidate as the real turn,
advance the user simulator, repeat until `max_total_turns`.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

import numpy as np

from simulation.simulate import ChatSessionSimulator, get_tracker_client
from simulation.modules.tracker import track_intent
from simulation.reward import multiturn_aware_reward
from utils.template import strip_system_prompt
from utils.api_tracking import sum_stats

logger = logging.getLogger(__name__)


def _get_conversation(session) -> List[Dict[str, str]]:
    """Unwrap use_tracker=True's {'conversation': [...], 'intent_states': [...]} dict format."""
    return session["conversation"] if isinstance(session, dict) else session


def _get_turn_stats(session) -> dict:
    """Extract this call's single generated turn's total api_stats (max_new_turns=1 here)."""
    if isinstance(session, dict) and session.get("turn_stats"):
        return session["turn_stats"][-1].get("total_stats") or {}
    return {}


def generate_multiturn_dataset(
    *,
    task_desc: str,
    single_turn_prompt: str,
    single_turn_completion: str,
    single_turn_metadata: Dict[str, Any],
    user_generation_kwargs: Dict[str, Any],
    assistant_generation_kwargs: Dict[str, Any],
    reward_generation_kwargs: Optional[Dict[str, Any]] = None,
    alpha: float = 1.0,
    beta: float = 0.5,
    gamma: float = 0.5,
    lam: float = 0.5,
    method: str = "dynapro",
    region: str = "us-east-1",
    dynapro_prompt_ratio: float = 0.5,
    num_candidate_responses: int = 2,
    max_total_turns: int = 14,
    max_new_turns: int = 4,
    num_samples: int = 3,
    max_workers: int = 8,
    max_metric_workers: int = 8,
) -> Dict[str, Any]:
    """
    Generate a synthetic conversation in nested format:
    {
      "single_turn_prompt": ...,
      "single_turn_completion": ...,
      "single_turn_metadata": ...,
      "initial_user_api_stats": {...},
      "turns": [
        {
          "prompt": [ ... messages up to user turn ... ],
          "responses": [
            {
              "completion": ..., "method": ..., "score": ..., "sessions": ..., "rewards": ...,
              "generation_api_stats": ...,  # cost to generate this one candidate
              "scoring_api_stats": ...,     # cost of the look-ahead rollouts + judges used to score it
              "api_stats": ...,             # generation_api_stats + scoring_api_stats
            }, ...
          ]
        },
        ...
      ]
    }
    """
    reward_generation_kwargs = reward_generation_kwargs or {}

    sim = ChatSessionSimulator()
    chat_history: List[Dict[str, str]] = []

    base_sim_args = {
        "task_desc": task_desc,
        "single_turn_prompt": single_turn_prompt,
        "assistant_generation_kwargs": assistant_generation_kwargs,
        "user_generation_kwargs": user_generation_kwargs,
        "region": region,
    }

    multiturn_data: Dict[str, Any] = {
        "single_turn_prompt": single_turn_prompt,
        "single_turn_completion": single_turn_completion,
        "single_turn_metadata": single_turn_metadata,
        "turns": [],
    }

    # ── 1) initial user turn ────────────────────────────────────────────────
    first_session = sim.run_chat_simulation(
        **base_sim_args, method="none", use_tracker=False,
        num_samples=1, chat_history=chat_history, max_new_turns=1, max_workers=1, verbose=False,
    )[0]
    first_user_msg = _get_conversation(first_session)[-1]
    chat_history.append(first_user_msg)
    multiturn_data["initial_user_api_stats"] = _get_turn_stats(first_session)

    # ── 2) loop to fill up to max_total_turns ───────────────────────────────
    # Intent state is carried across decision turns. It starts empty and is
    # updated only from the committed conversation history (never from rollouts).
    tracker_client = get_tracker_client(region)
    previous_state: Optional[Dict[str, Any]] = None

    while len(chat_history) < max_total_turns:
        # a) one tracker call per decision turn: I_t from the committed history
        # plus the previous state. Both DynaPro candidates receive this same I_t;
        # the `none` candidate never receives it.
        shared_state, tracker_stats = track_intent(
            list(chat_history),
            client=tracker_client,
            task_desc=task_desc,
            previous_state=previous_state,
        )

        # sample assistant candidates — two separate batches so the `none` candidate
        # never consumes intent state
        num_dynapro = int(num_candidate_responses * dynapro_prompt_ratio)
        num_none = num_candidate_responses - num_dynapro

        candidates: List[Dict[str, str]] = []  # [{"completion": ..., "method": ..., "api_stats": ...}, ...]

        if num_dynapro > 0:
            dynapro_sessions = sim.run_chat_simulation(
                **base_sim_args, method=method, use_tracker=False,
                initial_intent_state=shared_state,
                num_samples=num_dynapro, chat_history=chat_history,
                max_workers=max_workers, max_new_turns=1, verbose=False,
                dynapro_prompt_ratio=1.0,  # every sample in this batch is a dynapro candidate (default 0.0 made them all 'none')
            )
            candidates += [
                {
                    "completion": _get_conversation(s)[-1]["content"],
                    "method": method,
                    "api_stats": _get_turn_stats(s),
                }
                for s in dynapro_sessions
            ]

        if num_none > 0:
            none_sessions = sim.run_chat_simulation(
                **base_sim_args, method="none", use_tracker=False,
                num_samples=num_none, chat_history=chat_history,
                max_workers=max_workers, max_new_turns=1, verbose=False,
            )
            candidates += [
                {
                    "completion": _get_conversation(s)[-1]["content"],
                    "method": "none",
                    "api_stats": _get_turn_stats(s),
                }
                for s in none_sessions
            ]

        # b) score each candidate via the look-ahead reward (fixed baseline
        # rollout regardless of candidate's own method — see reward.py).
        # Candidates are independent, so they are scored concurrently.
        turn_prompt = list(chat_history)

        def _score_candidate(cand: Dict[str, Any]) -> Dict[str, Any]:
            completion = cand["completion"]
            temp_history = chat_history + [{"role": "assistant", "content": completion}]
            rewards, sessions = multiturn_aware_reward(
                task_desc=task_desc,
                single_turn_prompt=single_turn_prompt,
                single_turn_completion=single_turn_completion,
                metadata=single_turn_metadata,
                reward_generation_kwargs=reward_generation_kwargs,
                alpha=alpha,
                beta=beta,
                gamma=gamma,
                lam=lam,
                chat_history=temp_history,
                assistant_generation_kwargs=assistant_generation_kwargs,
                user_generation_kwargs=user_generation_kwargs,
                region=region,
                num_samples=num_samples,
                max_new_turns=max_new_turns,
                max_workers=max_workers,
                max_metric_workers=max_metric_workers,
                return_details=True,
                verbose=False,
            )
            scoring_api_stats = sum_stats(*rewards["api_stats"])
            return {
                "completion": completion,
                "method": cand["method"],
                "score": float(np.mean(rewards["MR"])),
                "sessions": sessions,
                "rewards": rewards,
                "generation_api_stats": cand["api_stats"],
                "scoring_api_stats": scoring_api_stats,
                "api_stats": sum_stats(cand["api_stats"], scoring_api_stats),
            }

        # pool.map keeps candidate order; an exception in any candidate propagates
        # and drops the conversation, same as before
        with ThreadPoolExecutor(max_workers=len(candidates)) as pool:
            responses_with_scores: List[Dict[str, Any]] = list(pool.map(_score_candidate, candidates))
        scores: List[float] = [r["score"] for r in responses_with_scores]

        logger.info(
            f"Turn {len(chat_history) // 2 + 1}: "
            + ", ".join(f"{c['method']} candidate {i} MR={s:.3f}" for i, (c, s) in enumerate(zip(candidates, scores)))
        )

        # The shared pre-response I_t is stored once per decision turn, regardless of
        # which candidate wins. Rollout conversations never write to it.
        multiturn_data["turns"].append(
            {
                "prompt": strip_system_prompt(turn_prompt.copy()),
                "intent_state": shared_state,
                "tracker_stats": tracker_stats,
                "responses": responses_with_scores,
            }
        )
        previous_state = shared_state  # carried to the next decision turn

        # c) pick best assistant response
        best_idx = int(max(range(len(scores)), key=lambda i: scores[i]))
        best_response = responses_with_scores[best_idx]["completion"]
        chat_history.append({"role": "assistant", "content": best_response})

        if len(chat_history) >= max_total_turns:
            break

        # d) advance with one real user turn, drawn from the winning candidate's
        # look-ahead rollouts (longest one, for the fullest trajectory)
        rollout_sessions = sorted(responses_with_scores[best_idx]["sessions"], key=len)
        next_user_msg = rollout_sessions[-1][len(chat_history)]["content"]
        chat_history.append({"role": "user", "content": next_user_msg})

        if sim._should_terminate_conversation(next_user_msg):
            logger.info("Conversation terminated by user.")
            break

    return multiturn_data