# simulation/metrics/token_amount.py
from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
import tiktoken

from simulation.metric import SingleTurnOrChatMetric, BaseMetric


def num_tokens_from_string(string: str, encoding_name: str = "cl100k_base") -> int:
    encoding = tiktoken.get_encoding(encoding_name)
    return len(encoding.encode(string, disallowed_special=()))


@SingleTurnOrChatMetric.register_metric("token_amount")
class TokenAmountMetric(BaseMetric):
    """Assistant token cost (in k-tokens) — a cheap penalty term for MR."""

    def __init__(self, encoding_name: str = "cl100k_base"):
        self.encoding_name = encoding_name

    def score(
        self,
        prompt: str,
        groundtruth: str,
        completion: Optional[str],
        messages: Optional[List[Dict[str, str]]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[float, dict]:
        if messages is None:
            raise ValueError("`messages` must be provided for TokenAmountMetric.")
        assistant_text = " ".join(m["content"] for m in messages if m["role"] == "assistant")
        return num_tokens_from_string(assistant_text, self.encoding_name) / 1000.0, {}