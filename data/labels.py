# data/labels.py
"""
Tokenize chat messages for SFT, with optional masking of externally supplied intent-state tokens.

Llama-3.1-8B-Instruct's chat template has no generation markers, so TRL's assistant_only_loss
cannot be used. Intent masking is done here, on character spans of the rendered text:

  - mask_intent=False: labels == input_ids (the original CollabLLM full-sequence supervision).
  - mask_intent=True:  tokens inside each intent block get label -100; every other token,
                       including user, system and assistant tokens, keeps its label.

Sequences longer than max_length raise an error. They are never truncated silently.
"""

from typing import Any, Dict, List, Sequence

from simulation.modules.intent_format import INTENT_HEADER

EOT = "<|eot_id|>"


def intent_char_spans(text: str) -> List[tuple]:
    """Character spans (start, end) of every rendered intent block: from its header to the <|eot_id|> that closes its user turn."""
    spans, pos = [], 0
    while True:
        start = text.find(INTENT_HEADER, pos)
        if start < 0:
            break
        end = text.find(EOT, start)
        if end < 0:
            raise ValueError("Intent block is not followed by <|eot_id|>; template layout changed.")
        spans.append((start, end))
        pos = end
    return spans


def grad_accum_for_effective_batch(effective: int, per_device: int, world_size: int) -> int:
    """Gradient-accumulation steps that keep effective = per_device * accum * world_size exactly. Raises if not divisible."""
    denom = per_device * world_size
    if effective % denom != 0:
        raise ValueError(f"effective batch {effective} is not divisible by per_device*world = {denom}.")
    return effective // denom


def check_dpo_lengths(split, tokenizer, *, max_length: int, max_prompt_length: int, name: str) -> Dict[str, int]:
    """
    Raise (never truncate) if a DPO row would exceed the limits. prompt is the chat-templated prompt
    string; chosen/rejected already end with EOS. One token is reserved for a possible extra BOS.
    Returns the worst-case lengths for logging.
    """
    worst = {"prompt": 0, "prompt+chosen": 0, "prompt+rejected": 0}
    for i, row in enumerate(split):
        p = len(tokenizer(row["prompt"], add_special_tokens=False)["input_ids"]) + 1
        c = len(tokenizer(row["chosen"], add_special_tokens=False)["input_ids"])
        r = len(tokenizer(row["rejected"], add_special_tokens=False)["input_ids"])
        worst["prompt"] = max(worst["prompt"], p)
        worst["prompt+chosen"] = max(worst["prompt+chosen"], p + c)
        worst["prompt+rejected"] = max(worst["prompt+rejected"], p + r)
        if p > max_prompt_length or p + c > max_length or p + r > max_length:
            raise ValueError(
                f"[{name}] row {i}: prompt={p}, chosen={c}, rejected={r} exceeds "
                f"max_prompt_length={max_prompt_length} or max_length={max_length}. "
                "Refusing to truncate silently."
            )
    return worst


def build_example(messages: Sequence[Dict[str, Any]], tokenizer, *, mask_intent: bool, max_length: int) -> Dict[str, List[int]]:
    text = tokenizer.apply_chat_template(list(messages), tokenize=False)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    if len(ids) > max_length:
        raise ValueError(f"Sequence has {len(ids)} tokens, above max_length={max_length}. Refusing to truncate silently.")
    labels = list(ids)
    if mask_intent:
        spans = intent_char_spans(text)
        for idx, (s, e) in enumerate(enc["offset_mapping"]):
            if any(s < b and e > a for a, b in spans):
                labels[idx] = -100
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}
