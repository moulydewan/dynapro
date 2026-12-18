# data/multiturn.py
"""
DynaPro multi-turn dataset loader + SFT/DPO/inputs exporter.

Consumes the nested output of simulation/synthetic.py's generate_multiturn_dataset:
[
  {
    "single_turn_prompt": ...,
    "single_turn_completion": ...,
    "single_turn_metadata": ...,
    "turns": [
      {
        "prompt": [ {role, content}, ... ],
        "responses": [
          {
            "completion": ..., "method": ..., "score": ..., "sessions": [...], "rewards": {...},
            "generation_api_stats": {...}, "scoring_api_stats": {...}, "api_stats": {...},
          },
          ...
        ]
      },
      ...
    ]
  },
  ...
]

Note: the raw JSON produced by synthetic.py (with full "sessions" and "rewards") is the
extended offline copy — keep it for debugging/audit. This loader strips "sessions" and the
per-metric "rewards" lists during flattening; "method", "score", and the api_stats fields
(token/time cost — not dollar cost) carry through to the flat rows used for SFT/DPO/HF export.
"""

from __future__ import annotations

import os
import random
from typing import Any, Dict, List, Optional, Sequence, Union

from datasets import Dataset, DatasetDict, load_dataset, load_from_disk

from simulation.prompts import SYSTEM_PROMPT
from simulation.modules.intent_format import format_intent_block, build_system_with_intent, build_intent_messages

_REQUIRED: set[str] = {
    "prompt",
    "completion",
    "conv_id",
    "score",
    "single_turn_prompt",
    "single_turn_completion",
    "single_turn_metadata",
}

import logging
logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# uniform splitter                                                            #
# --------------------------------------------------------------------------- #
def _uniform_split(
    full_ds: Dataset,
    *,
    eval_ratio: float,
    n_eval: Optional[int],
    seed: int,
) -> DatasetDict:
    k = n_eval if n_eval is not None else int(eval_ratio * len(full_ds))
    k = min(k, len(full_ds))

    random.seed(seed)
    eval_idx = set(random.sample(range(len(full_ds)), k=k))
    train_idx = [i for i in range(len(full_ds)) if i not in eval_idx]

    return DatasetDict(
        {
            "train": full_ds.select(train_idx),
            "eval": full_ds.select(sorted(eval_idx)),
        }
    )


# --------------------------------------------------------------------------- #
# main class                                                                  #
# --------------------------------------------------------------------------- #
def conversation_split(conv_ids, *, eval_ratio: Optional[float], n_eval: Optional[int], seed: int):
    """
    One shared conversation-level split. Call it with the same conversation ids and seed for every
    dataset (SFT, SFT-Intent, DPO, DPO-Intent), so each conversation lands in the same split everywhere.
    Returns (train_ids, eval_ids), both sorted.
    """
    ids = sorted(set(conv_ids))
    k = n_eval if n_eval is not None else int((eval_ratio or 0.0) * len(ids))
    eval_ids = set(random.Random(seed).sample(ids, k=min(k, len(ids))))
    return [c for c in ids if c not in eval_ids], sorted(eval_ids)


def _pairs_to_ds(rows: List[Dict[str, Any]]) -> Dataset:
    """DPO rows as a Dataset, without the internal conv_id column."""
    rows = [{k: v for k, v in r.items() if k != "conv_id"} for r in rows]
    if not rows:
        return Dataset.from_dict({})
    return Dataset.from_dict({k: [r[k] for r in rows] for k in rows[0]})


class MultiturnDataset:
    def __init__(
        self,
        data_or_local_dir_or_hf_repo_or_nested: Union[List[Dict[str, Any]], str],
        *,
        seed: int = 42,
        add_system_prompt: bool = True,
    ):
        self.seed = seed
        self.sys_msg = [{"role": "system", "content": SYSTEM_PROMPT}] if add_system_prompt else []

        if isinstance(data_or_local_dir_or_hf_repo_or_nested, list):
            raw_list = data_or_local_dir_or_hf_repo_or_nested
        elif os.path.exists(str(data_or_local_dir_or_hf_repo_or_nested)):
            ds_dict = load_from_disk(str(data_or_local_dir_or_hf_repo_or_nested))  # type: ignore
            raw_list = [dict(r) for r in ds_dict.flatten()]
        else:
            ds_dict = load_dataset(str(data_or_local_dir_or_hf_repo_or_nested), trust_remote_code=True)  # type: ignore
            raw_list = [dict(r) for _, split in ds_dict.items() for r in split]

        if not raw_list:
            raise ValueError("Loaded dataset is empty.")

        if isinstance(raw_list[0], dict) and "turns" in raw_list[0]:
            self.data = self._flatten_nested(raw_list)
        else:
            if not _REQUIRED.issubset(raw_list[0]):
                missing = _REQUIRED - set(raw_list[0])
                raise ValueError(f"Missing required keys in flat data: {missing}")
            for row in raw_list:
                if not isinstance(row["prompt"], Sequence):
                    raise TypeError("`prompt` must be a list of messages.")
                row.setdefault("turn_id", len(row["prompt"]))
            self.data = raw_list  # type: ignore

        if not self.data:
            raise ValueError("No valid rows after processing input.")

    def push_to_hub(
        self,
        repo_id: str,
        *,
        private: bool = False,
        token: Optional[str] = None,
        split: Optional[str] = None,
    ) -> DatasetDict:
        ds = Dataset.from_dict({k: [row[k] for row in self.data] for k in self.data[0]})
        return ds.push_to_hub(repo_id, private=private, token=token, split=split)

    def _flatten_nested(self, nested: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Flatten nested conversations into flat rows.

        "method" and the api_stats fields (token/time cost, not dollar cost) are
        carried through from each response dict — "sessions" (full look-ahead
        rollouts) and the raw "rewards" breakdown are dropped here; they stay in
        the raw JSON as the extended offline copy.
        """
        flat = []
        for base_conv_id, convo in enumerate(nested):
            for key in {"single_turn_prompt", "single_turn_completion", "single_turn_metadata", "turns"}:
                if key not in convo:
                    raise ValueError(f"Missing key '{key}' in nested conversation.")
            st_prompt = convo["single_turn_prompt"]
            st_completion = convo["single_turn_completion"]
            st_metadata = convo["single_turn_metadata"]

            for turn in convo["turns"]:
                if "prompt" not in turn or "responses" not in turn:
                    raise ValueError("Each turn must have 'prompt' and 'responses'.")
                prompt_msgs = turn["prompt"]
                if not isinstance(prompt_msgs, Sequence):
                    raise TypeError("`turn['prompt']` must be a list of messages.")
                turn_id = len(prompt_msgs)
                for resp in turn["responses"]:
                    if "completion" not in resp or "score" not in resp:
                        raise ValueError("Each response must have 'completion' and 'score'.")
                    flat.append(
                        {
                            "prompt": prompt_msgs,
                            "completion": resp["completion"],
                            "conv_id": base_conv_id,
                            "score": resp["score"],
                            "method": resp.get("method"),
                            "single_turn_prompt": st_prompt,
                            "single_turn_completion": st_completion,
                            "single_turn_metadata": st_metadata,
                            "turn_id": turn_id,
                            # shared pre-response I_t for this decision turn (same for every candidate in the turn)
                            "intent_state": turn.get("intent_state"),
                            "api_stats": resp.get("api_stats"),
                            "generation_api_stats": resp.get("generation_api_stats"),
                            "scoring_api_stats": resp.get("scoring_api_stats"),
                        }
                    )
        return flat

    # ------------------------------------------------------------------ #
    # SFT                                                                #
    # ------------------------------------------------------------------ #
    def _system_with_intent(self, state: Optional[Dict[str, Any]]) -> List[Dict[str, str]]:
        """System message for the intent-conditioned variants: DynaPro system prompt + intent block."""
        if state is None:
            raise ValueError("Intent-conditioned export needs a shared intent_state on every decision turn.")
        if not self.sys_msg:
            return [{"role": "system", "content": format_intent_block(state)}]
        return [{"role": "system", "content": build_system_with_intent(self.sys_msg[0]["content"], state)}]

    def _state_at(self, cid: int, turn_id: int) -> Dict[str, Any]:
        """Shared pre-response intent state of the decision turn whose prompt has length `turn_id`."""
        if not hasattr(self, "_turn_states"):
            self._turn_states: Dict[tuple, Dict[str, Any]] = {}
            for r in self.data:
                if r.get("intent_state") is not None:
                    self._turn_states.setdefault((r["conv_id"], r["turn_id"]), r["intent_state"])
        state = self._turn_states.get((cid, turn_id))
        if state is None:
            raise ValueError(
                f"No shared intent state for conv {cid}, decision turn {turn_id}. "
                "Regenerate the data with per-turn states (simulation/synthetic.py)."
            )
        return state

    def _turn_intent_messages(self, cid: int, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Turn-specific placement. The user message at index j ends the decision turn whose prompt has
        length j+1, so it carries that turn's shared state. Historical states keep their positions.
        """
        base = self.sys_msg[0]["content"] if self.sys_msg else SYSTEM_PROMPT
        states = [self._state_at(cid, j + 1) for j, m in enumerate(messages) if m["role"] == "user"]
        return build_intent_messages(messages, states, base)

    def _prompt_for(self, cid: int, prompt: List[Dict[str, Any]], with_intent: bool, placement: str) -> List[Dict[str, Any]]:
        if not with_intent:
            return self.sys_msg + prompt
        if placement == "turn":
            return self._turn_intent_messages(cid, prompt)
        if placement == "system":  # legacy
            return self._system_with_intent(self._state_at(cid, len(prompt))) + prompt
        raise ValueError(f"Unknown intent_placement: {placement!r}")

    def _sft_all_turns(
        self,
        *,
        eval_ratio: Optional[float],
        n_eval: Optional[int],
        with_intent: bool,
    ) -> DatasetDict:
        """
        One SFT example per assistant decision turn: the highest-scoring candidate at that
        turn (any method, `none` included), conditioned on the history up to that turn.
        Splits are made by conversation so turns of one conversation never straddle train/eval.
        """
        per_conv: Dict[int, List[Dict[str, Any]]] = {}
        groups: Dict[tuple, List[Dict[str, Any]]] = {}
        for r in self.data:
            groups.setdefault((r["conv_id"], r["turn_id"]), []).append(r)
        for (cid, _), items in sorted(groups.items()):
            best = max(items, key=lambda r: r["score"])
            system = self._system_with_intent(best.get("intent_state")) if with_intent else self.sys_msg
            messages = system + best["prompt"] + [{"role": "assistant", "content": best["completion"]}]
            per_conv.setdefault(cid, []).append({"messages": messages})

        conv_ids = sorted(per_conv)
        rng = random.Random(self.seed)
        k = n_eval if n_eval is not None else int((eval_ratio or 0.0) * len(conv_ids))
        eval_convs = set(rng.sample(conv_ids, k=min(k, len(conv_ids))))
        train_rows = [m for cid in conv_ids if cid not in eval_convs for m in per_conv[cid]]
        eval_rows = [m for cid in sorted(eval_convs) for m in per_conv[cid]]
        return DatasetDict({
            "train": Dataset.from_list(train_rows),
            "eval": Dataset.from_list(eval_rows),
        })

    def to_sft_dataset(
        self,
        *,
        n_eval: Optional[int] = None,
        eval_ratio: Optional[float] = 0.0,
        lower_bound_metric: Optional[str] = None,
        lower_bound: Optional[float] = 0.0,
        per_turn: bool = False,
        with_intent: bool = False,
        intent_placement: str = "turn",
    ) -> DatasetDict:
        """
        per_turn=False (default): one complete winning conversation per example, from the latest winning
            decision turn of each conversation (original CollabLLM conversation-level SFT).
        per_turn=True: legacy, one example per decision turn (intent there is system-message only).
        with_intent=True, intent_placement="turn": each user message carries its own turn's shared state;
            the system message is the fixed DynaPro prompt + INTENT_SYSTEM_EXPLANATION.
        The split is one shared conversation-level split (conversation_split).
        """
        if per_turn:
            if with_intent and intent_placement != "system":
                raise ValueError("per_turn=True supports only the legacy intent_placement='system'.")
            return self._sft_all_turns(eval_ratio=eval_ratio, n_eval=n_eval, with_intent=with_intent)

        best_examples = {}
        for row in self.data:
            cid = row["conv_id"]
            prev = best_examples.get(cid)
            if prev is None or row["turn_id"] > prev["turn_id"] or (
                row["turn_id"] == prev["turn_id"] and row["score"] > prev["score"]
            ):
                best_examples[cid] = row

        serialized_dialogues = []
        dialogue_conv_ids = []
        for row in best_examples.values():
            if lower_bound_metric:
                try:
                    value = row.get(lower_bound_metric)
                    value = float(value)
                except Exception as e:
                    logger.error(f"Failed to extract metric '{lower_bound_metric}' from row: {row} — {e}")
                    continue
                if value < lower_bound:
                    logger.warning(
                        f"Filtered out conv_id={row['conv_id']} (turn_id={row['turn_id']}) "
                        f"due to {lower_bound_metric}={value:.3f} < {lower_bound:.3f}"
                    )
                    continue

            if not isinstance(row["prompt"], list):
                raise TypeError("Expected `prompt` to be a list of messages.")

            asst = {"role": "assistant", "content": row["completion"]}
            if with_intent and intent_placement == "turn":
                messages = self._turn_intent_messages(row["conv_id"], row["prompt"] + [asst])
            elif with_intent:
                raise ValueError("Conversation-level SFT with intent needs intent_placement='turn'.")
            else:
                messages = self.sys_msg + row["prompt"] + [asst]
            serialized_dialogues.append(messages)
            dialogue_conv_ids.append(row["conv_id"])

        logger.info(
            f"Converted {len(serialized_dialogues)} dialogues "
            f"(filter: {lower_bound_metric} ≥ {lower_bound}); "
            f"retention ratio: {len(serialized_dialogues)/len(best_examples):.2f}"
        )

        all_ids = sorted({r["conv_id"] for r in self.data})
        train_ids, eval_ids = conversation_split(all_ids, eval_ratio=eval_ratio, n_eval=n_eval, seed=self.seed)
        self.split_info = {"train_conv_ids": train_ids, "eval_conv_ids": eval_ids}
        eval_set = set(eval_ids)
        return DatasetDict({
            "train": Dataset.from_dict({"messages": [m for m, c in zip(serialized_dialogues, dialogue_conv_ids) if c not in eval_set]}),
            "eval": Dataset.from_dict({"messages": [m for m, c in zip(serialized_dialogues, dialogue_conv_ids) if c in eval_set]}),
        })

    # ------------------------------------------------------------------ #
    # DPO                                                                #
    # ------------------------------------------------------------------ #
    def to_dpo_dataset(
        self,
        *,
        minimum_gap: float = 0.0,
        n_eval: Optional[int] = None,
        eval_ratio: Optional[float] = 0.0,
        with_intent: bool = False,
        intent_placement: str = "turn",
        split: str = "conversation",
    ) -> DatasetDict:
        """
        Offline DPO pairs per decision turn: highest vs lowest scoring candidate (selection unchanged).
        Chosen and rejected share one prompt. With with_intent=True, the prompt holds the turn-specific
        shared states (intent_placement="turn") and the fixed system explanation.
        split="conversation" (default): the shared conversation-level split (conversation_split).
        split="uniform": legacy row-level split.
        """
        grouped: Dict[tuple, List[Dict[str, Any]]] = {}
        for r in self.data:
            grouped.setdefault((r["conv_id"], r["turn_id"]), []).append(r)

        pairs = []
        for (cid, _tid), items in grouped.items():
            if len(items) < 2:
                continue
            items = sorted(items, key=lambda r: r["score"], reverse=True)
            if items[0]["score"] - items[-1]["score"] < minimum_gap:
                continue
            pairs.append(
                {
                    "conv_id": cid,
                    "prompt": self._prompt_for(cid, items[0]["prompt"], with_intent, intent_placement),
                    "chosen": items[0]["completion"],
                    "rejected": items[-1]["completion"],
                    "score_chosen": items[0]["score"],
                    "score_rejected": items[-1]["score"],
                }
            )

        logger.info(f"Converted {len(pairs)} pairs (minimum_gap={minimum_gap}, ratio={len(pairs)/len(self.data):.2f})")

        if not pairs:
            return DatasetDict({"train": Dataset.from_dict({}), "eval": Dataset.from_dict({})})

        if split == "uniform":  # legacy row-level split
            return _uniform_split(_pairs_to_ds(pairs), eval_ratio=eval_ratio, n_eval=n_eval, seed=self.seed)

        all_ids = sorted({r["conv_id"] for r in self.data})
        train_ids, eval_ids = conversation_split(all_ids, eval_ratio=eval_ratio, n_eval=n_eval, seed=self.seed)
        self.split_info = {"train_conv_ids": train_ids, "eval_conv_ids": eval_ids}
        eval_set = set(eval_ids)
        return DatasetDict({
            "train": _pairs_to_ds([p for p in pairs if p["conv_id"] not in eval_set]),
            "eval": _pairs_to_ds([p for p in pairs if p["conv_id"] in eval_set]),
        })

    # ------------------------------------------------------------------ #
    # Inputs                                                             #
    # ------------------------------------------------------------------ #
    def to_inputs_dataset(
        self,
        *,
        n_eval: Optional[int] = None,
        eval_ratio: Optional[float] = 0.0,
    ) -> DatasetDict:
        unique: Dict[tuple, Dict[str, Any]] = {}
        for r in self.data:
            key = (r["conv_id"], r["turn_id"])
            if key not in unique:
                unique[key] = r
            r["prompt"] = self.sys_msg + r["prompt"]

        keep_keys = ["prompt", "single_turn_prompt", "single_turn_completion", "single_turn_metadata"]
        records = [{k: row[k] for k in keep_keys} for row in unique.values()]
        if not records:
            return DatasetDict({"train": Dataset.from_dict({}), "eval": Dataset.from_dict({})})

        full_ds = Dataset.from_dict({k: [rec[k] for rec in records] for k in keep_keys})
        return _uniform_split(full_ds, eval_ratio=eval_ratio, n_eval=n_eval, seed=self.seed)

    # ------------------------------------------------------------------ #
    # misc                                                               #
    # ------------------------------------------------------------------ #
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx: int):
        return self.data[idx]